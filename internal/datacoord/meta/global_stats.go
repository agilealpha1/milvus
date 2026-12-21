// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package meta

import (
	"cmp"
	"context"
	"iter"
	"maps"
	"math"
	"slices"
	"strconv"
	"time"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/metastore"
	"github.com/milvus-io/milvus/internal/metastore/model"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// GlobalStatsMeta owns current descriptors. Writers acquire globalStatsMu
// after segment writer locks and hold it through joint publication.
// Published Infos are immutable: writers clone and replace them after persistence.
// Owner identities stay with diffs until safe consolidation; no historical Infos are stored.
type GlobalStatsMeta struct {
	byCollection map[int64]globalStatsFields
	// First covered version by segment. DataViews own their projections and never borrow this index.
	// TODO: retire per-segment tracking only after all writes guarantee compatible diffs and no gaps remain.
	merged map[model.GlobalStatsKey]map[int64]int64
	// Import receipts stay outside all published snapshots until CommitImport.
	imports map[int64]model.ImportGlobalStats
}

type globalStatsFields map[globalStatsField]map[int64]*model.GlobalStatsInfo

type globalStatsField struct {
	vchannel string
	fieldID  int64
}

func (g *GlobalStatsMeta) fieldInstances(collectionID int64, vchannel string, fieldID int64) map[int64]*model.GlobalStatsInfo {
	if g == nil {
		return nil
	}
	return g.byCollection[collectionID][globalStatsField{vchannel, fieldID}]
}

func (g *GlobalStatsMeta) get(key model.GlobalStatsKey) *model.GlobalStatsInfo {
	return g.fieldInstances(key.CollectionID, key.VChannel, key.FieldID)[key.GlobalID]
}

func (g *GlobalStatsMeta) put(info *model.GlobalStatsInfo) {
	key := info.Key
	if g.byCollection == nil {
		g.byCollection = make(map[int64]globalStatsFields)
	}
	fields := g.byCollection[key.CollectionID]
	if fields == nil {
		fields = make(globalStatsFields)
		g.byCollection[key.CollectionID] = fields
	}
	field := globalStatsField{key.VChannel, key.FieldID}
	if fields[field] == nil {
		fields[field] = make(map[int64]*model.GlobalStatsInfo)
	}
	fields[field][key.GlobalID] = info
}

func (g *GlobalStatsMeta) isMerged(info *model.GlobalStatsInfo, id int64) bool {
	from := g.merged[info.Key][id]
	return from > 0 && from <= info.Version
}

// Called with globalStatsMu held, after the segment and Global actions have committed.
func (g *GlobalStatsMeta) publish(infos []*model.GlobalStatsInfo, actions []metastore.UpdateAction) {
	for _, action := range actions {
		if receipt, ok := action.Entry.(*metastore.ImportGlobalStatsEntry); ok {
			if action.Type == metastore.ActionDelete {
				delete(g.imports, receipt.SegmentID)
			} else {
				if g.imports == nil {
					g.imports = make(map[int64]model.ImportGlobalStats)
				}
				g.imports[receipt.SegmentID] = receipt.Deltas
			}
			continue
		}
		entry, ok := action.Entry.(*metastore.GlobalStatsColumn)
		if !ok || !entry.IsMerged() {
			continue
		}
		if action.Type == metastore.ActionDelete {
			delete(g.merged[entry.Key], entry.OwnerID)
			continue
		}
		if g.merged == nil {
			g.merged = make(map[model.GlobalStatsKey]map[int64]int64)
		}
		if g.merged[entry.Key] == nil {
			g.merged[entry.Key] = make(map[int64]int64)
		}
		g.merged[entry.Key][entry.OwnerID] = entry.Version
	}
	for _, info := range infos {
		g.put(info)
	}
}

func (g *GlobalStatsMeta) all() iter.Seq[*model.GlobalStatsInfo] {
	return func(yield func(*model.GlobalStatsInfo) bool) {
		for _, fields := range g.byCollection {
			for info := range fields.all() {
				if !yield(info) {
					return
				}
			}
		}
	}
}

func (fields globalStatsFields) all() iter.Seq[*model.GlobalStatsInfo] {
	return func(yield func(*model.GlobalStatsInfo) bool) {
		for _, instances := range fields {
			for _, info := range instances {
				if !yield(info) {
					return
				}
			}
		}
	}
}

func loadGlobalStats(ctx context.Context, catalog metastore.GenericCatalog) (*GlobalStatsMeta, error) {
	versions, err := metastore.ListGlobalStats(ctx, catalog)
	if err != nil {
		return nil, merr.Wrap(err, "recover global stats")
	}
	stats := &GlobalStatsMeta{merged: make(map[model.GlobalStatsKey]map[int64]int64)}
	for _, version := range versions {
		// Drops are calibrated against the recovered CollectionSource below.
		// The catalog validates the base and owner contributions independently.
		if version == nil {
			return nil, merr.WrapErrDataIntegrityMsg("missing global stats instance")
		}
		if stats.get(version.Key) != nil {
			return nil, merr.WrapErrDataIntegrityMsg("multiple global stats heads for one instance")
		}
		stats.merged[version.Key] = version.MergedFrom
		current := *version
		current.MergedFrom = nil
		stats.put(&current)
	}
	return stats, nil
}

// EnsureGlobalStats returns durable heads, including registered empty maps.
// Only registered formats may be advertised to writers.
func (m *Meta) EnsureGlobalStats(collectionID int64, vchannels []string, schema *schemapb.CollectionSchema) ([]*model.GlobalStatsInfo, error) {
	return m.initGlobalStats(collectionID, vchannels, schema, false)
}

// The gate controls first registration only. Persisted instances always recover.
func (m *Meta) initGlobalStats(collectionID int64, vchannels []string, schema *schemapb.CollectionSchema, recovering bool) ([]*model.GlobalStatsInfo, error) {
	fields, err := typeutil.BM25OutputFieldIDs(schema)
	if err != nil || len(fields) == 0 {
		return nil, err
	}
	if m == nil || m.globalStats == nil {
		return nil, merr.WrapErrServiceNotReadyMsg("global stats metadata has not been recovered")
	}
	m.globalStatsMu.Lock()
	defer m.globalStatsMu.Unlock()
	var collection *CollectionInfo
	if m.MetaStore != nil {
		collection = m.GetCollection(collectionID)
	}
	// A config event can wake registration before the typed cache is evicted.
	enabled, _ := strconv.ParseBool(Params.DataCoordCfg.EnableGlobalStats.GetValue())
	// Truncate advances existing heads before publishing the new channel cutoff.
	truncating := collection != nil && IsCollectionTruncating(collection.Properties)
	var heads, created []*model.GlobalStatsInfo
	for _, channel := range vchannels {
		for _, field := range fields {
			if instances := m.globalStats.fieldInstances(collectionID, channel, field); len(instances) != 0 {
				heads = slices.AppendSeq(heads, maps.Values(instances))
				continue
			}
			if !enabled || (recovering && truncating) {
				continue
			}
			if truncating {
				return nil, merr.WrapErrServiceNotReadyMsg("global stats registration is waiting for collection %d to finish truncating", collectionID)
			}
			key := model.GlobalStatsKey{CollectionID: collectionID, VChannel: channel, FieldID: field}
			info, err := m.globalStats.newInstance(key, model.GlobalStatsFormatMap)
			if err != nil {
				return nil, err
			}
			// A field added after truncate starts at the same fence as its channel's writers.
			if collection != nil && collection.ShardInfos[channel] != nil {
				info.TruncateTT = collection.ShardInfos[channel].LastTruncateTimeTick
			}
			created = append(created, info)
			heads = append(heads, info)
		}
	}
	for _, info := range created {
		if info.TruncateTT != 0 {
			info.Version = 1
			info.LastCompactionTime = time.Now().Unix()
		}
		actions := []metastore.UpdateAction{metastore.SaveGlobalStatsInfo(info)}
		if info.Version != 0 {
			actions = append(actions, metastore.SaveGlobalStatsVersion(model.GlobalStatsRef{Key: info.Key, Version: info.Version}),
				metastore.SaveGlobalStatsTruncate(info.Key, info.TruncateTT))
		}
		if err := m.Catalog.Update(m.Ctx, actions...); err != nil {
			return nil, err
		}
		m.globalStats.put(info)
	}
	return heads, nil
}

// All retained instances in this vchannel and field reserve their ID until GC.
func (g *GlobalStatsMeta) newInstance(key model.GlobalStatsKey, format string) (*model.GlobalStatsInfo, error) {
	var highest int64
	for id := range g.fieldInstances(key.CollectionID, key.VChannel, key.FieldID) {
		highest = max(highest, id)
	}
	if highest == math.MaxInt64 {
		return nil, merr.WrapErrServiceInternalMsg("global stats IDs exhausted for collection %d vchannel %s field %d", key.CollectionID, key.VChannel, key.FieldID)
	}
	key.GlobalID = highest + 1
	return &model.GlobalStatsInfo{Key: key, Format: format}, nil
}

func (g *GlobalStatsMeta) prepare(update *model.GlobalStatsUpdate) ([]*model.GlobalStatsInfo, []metastore.UpdateAction, error) {
	var infos []*model.GlobalStatsInfo
	var actions []metastore.UpdateAction
	for start := 0; start < len(update.Deltas); {
		first := update.Deltas[start]
		end := start + 1
		for end < len(update.Deltas) && first.CompareType(update.Deltas[end]) == 0 {
			end++
		}
		deltas := update.Deltas[start:end]
		start = end
		instances := g.fieldInstances(update.CollectionID, update.VChannel, first.FieldID)
		matched := false
		for _, id := range slices.Sorted(maps.Keys(instances)) {
			current := instances[id]
			if current.Format != first.Format || len(first.TargetGlobalIDs) > 0 && !slices.Contains(first.TargetGlobalIDs, id) {
				continue
			}
			matched = true
			next, diffAction, err := appendGlobalStatsDiffs(current, update, deltas)
			if err != nil {
				return nil, nil, err
			}
			var coverage []metastore.UpdateAction
			for _, delta := range deltas {
				if slices.Contains(current.Drops, delta.PartitionID) {
					continue
				}
				merged := delta.MergedSegments
				if update.Kind == model.GlobalStatsSegment {
					merged = update.OutputSegmentIDs
				}
				for _, segment := range merged {
					if !g.isMerged(current, segment) {
						coverage = append(coverage, metastore.SaveGlobalStatsMerged(current.Key, segment, current.Version+1))
					}
				}
				for _, segment := range delta.RetiredSegments {
					if g.isMerged(current, segment) {
						coverage = append(coverage, metastore.DropGlobalStatsMerged(current.Key, segment))
					}
				}
			}
			if next == nil {
				if len(coverage) == 0 {
					continue
				}
				next = current.CloneForAppend()
			}
			if current.Version == math.MaxInt64 {
				return nil, nil, merr.WrapErrServiceInternalMsg("global stats version exhausted")
			}
			next.Version = current.Version + 1
			if next.LastCompactionTime == 0 {
				next.LastCompactionTime = time.Now().Unix()
			}
			if err := next.Validate(); err != nil {
				return nil, nil, err
			}
			infos = append(infos, next)
			if current.Version == 0 {
				actions = append(actions, metastore.SaveGlobalStatsInfo(next))
			}
			actions = append(actions, metastore.SaveGlobalStatsVersion(model.GlobalStatsRef{Key: next.Key, Version: next.Version}))
			// Recovery requires a version as soon as the first diff or coverage key exists.
			if diffAction.Entry != nil {
				actions = append(actions, diffAction)
			}
			actions = append(actions, coverage...)
		}
		if !matched {
			return nil, nil, merr.WrapErrDataIntegrityMsg("no compatible global stats instance for field %d in vchannel %s", first.FieldID, update.VChannel)
		}
	}
	return infos, actions, nil
}

// Canonical supplies one contribution per partition in ascending order for this definition.
func appendGlobalStatsDiffs(current *model.GlobalStatsInfo, update *model.GlobalStatsUpdate, deltas []model.GlobalStatsDelta) (*model.GlobalStatsInfo, metastore.UpdateAction, error) {
	var next *model.GlobalStatsInfo
	dmlTs := update.DmlTs
	var diffFiles map[int64][]int64
	for _, delta := range deltas {
		if len(delta.FileIDs) == 0 || slices.Contains(current.Drops, delta.PartitionID) {
			continue
		}
		i := slices.IndexFunc(current.Partitions, func(p model.GlobalStatsPartition) bool { return p.PartitionID == delta.PartitionID })
		partition := model.GlobalStatsPartition{PartitionID: delta.PartitionID}
		if i >= 0 {
			partition = current.Partitions[i]
			if _, exists := partition.Diffs[update.Kind][update.OperationID]; exists {
				continue
			}
		}
		if next == nil {
			next = current.CloneForAppend()
			// An owner KV covers all its partitions with the same input timestamp.
			diffFiles = make(map[int64][]int64)
			for _, p := range current.Partitions {
				if old, ok := p.Diffs[update.Kind][update.OperationID]; ok {
					diffFiles[p.PartitionID] = old.FileIDs
					dmlTs = old.DmlTs
				}
			}
		}
		diffFiles[delta.PartitionID] = delta.FileIDs
		partition = partition.WithDiff(update.Kind, update.OperationID, model.GlobalStatsDiff{DmlTs: dmlTs, FileIDs: delta.FileIDs})
		if i < 0 {
			next.Partitions = append(next.Partitions, partition)
		} else {
			next.Partitions[i] = partition
		}
	}
	if next == nil {
		return nil, metastore.UpdateAction{}, nil
	}
	slices.SortFunc(next.Partitions, func(a, b model.GlobalStatsPartition) int { return cmp.Compare(a.PartitionID, b.PartitionID) })
	owner := metastore.GlobalStatsOwner{Key: next.Key, Type: update.Kind, OwnerID: update.OperationID}
	return next, metastore.SaveGlobalStatsDiff(owner, diffFiles, dmlTs), nil
}

// Without a diff, only View binding and pending import receipts need Global state.
func (m *Meta) needsGlobalStatsUpdate(segments map[int64]*SegmentInfo, viewCollectionID int64) bool {
	if m.globalStats == nil {
		return false
	}
	for id, segment := range segments {
		if segment.GetState() == commonpb.SegmentState_Growing {
			continue
		}
		m.globalStatsMu.RLock()
		tracked := len(m.globalStats.byCollection[viewCollectionID]) != 0 || m.globalStats.imports[id] != nil
		m.globalStatsMu.RUnlock()
		if tracked {
			return true
		}
	}
	return false
}

// UpdateFlushGlobalStatsOperator captures an owned, canonical flush update for publication under globalStatsMu.
func UpdateFlushGlobalStatsOperator(update *model.GlobalStatsUpdate) (UpdateOperator, error) {
	if update == nil || update.Kind != model.GlobalStatsSegment {
		return nil, merr.WrapErrServiceInternalMsg("global stats flush operator requires a flush update")
	}
	flush, err := update.Canonical()
	if err != nil {
		return nil, err
	}
	return func(pack *UpdateSegmentPack) bool {
		pack.globalUpdate = flush
		return true
	}, nil
}

func (pack *UpdateSegmentPack) validateFlushGlobalStats() error {
	update := pack.globalUpdate
	segment := pack.Segments[update.OperationID]
	if segment == nil || segment.GetCollectionID() != update.CollectionID || segment.GetInsertChannel() != update.VChannel {
		return merr.WrapErrServiceInternalMsg("global stats flush segment %d has a different scope", update.OperationID)
	}
	for _, delta := range update.Deltas {
		if delta.PartitionID != segment.GetPartitionID() {
			return merr.WrapErrServiceInternalMsg("global stats flush delta has an unrelated partition")
		}
	}
	return nil
}

// prepareGlobalStats uses the same live partition list as the collection view.
// A late producer must not recreate a partition already drained from drops.
func (m *Meta) prepareGlobalStats(update *model.GlobalStatsUpdate) ([]*model.GlobalStatsInfo, []metastore.UpdateAction, error) {
	// Read the committed segment under globalStatsMu, before the flush's clone is published.
	var flush *SegmentInfo
	if update.Kind == model.GlobalStatsSegment {
		flush = m.Segments.GetSegment(update.OperationID)
		if segmentOwnerComplete(flush) {
			return nil, nil, nil
		}
	}
	if m.MetaStore != nil {
		collection := m.GetCollection(update.CollectionID)
		// A replica shard can flush before the cross-channel CREATE callback publishes its scope.
		if flush != nil && collection == nil {
			return nil, nil, merr.WrapErrServiceNotReadyMsg("BM25 flush is waiting for collection %d", update.CollectionID)
		}
		if !collection.IsCreated() {
			return nil, nil, nil
		}
		filtered := *update
		filtered.Deltas = make([]model.GlobalStatsDelta, 0, len(update.Deltas))
		for _, delta := range update.Deltas {
			if !slices.Contains(collection.Partitions, delta.PartitionID) {
				if flush != nil && !slices.Contains(collection.DroppingPartitions, delta.PartitionID) {
					return nil, nil, merr.WrapErrServiceNotReadyMsg("BM25 flush is waiting for partition %d", delta.PartitionID)
				}
				continue
			}
			filtered.Deltas = append(filtered.Deltas, delta)
		}
		update = &filtered
	}
	return m.globalStats.prepare(update)
}

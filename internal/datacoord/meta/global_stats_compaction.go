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
	"context"
	"math"
	"slices"
	"time"

	"github.com/milvus-io/milvus/internal/metastore"
	"github.com/milvus-io/milvus/internal/metastore/model"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// ApplyGlobalStatsCompaction adopts the validated update from GlobalStatsCompactionResultFromProto.
// globalStatsMu orders it with append-only flush and segment-compaction publications.
func (m *Meta) ApplyGlobalStatsCompaction(ctx context.Context, update *model.GlobalStatsCompactionUpdate) (model.GlobalStatsRef, bool, error) {
	var empty model.GlobalStatsRef
	changed := false
	defer func() {
		if changed {
			m.RecomputeDataView(m.Ctx, update.Key.CollectionID)
		}
	}()
	m.globalStatsMu.Lock()
	defer m.globalStatsMu.Unlock()
	if err := ctx.Err(); err != nil {
		return empty, false, err
	}
	if m.globalStats == nil || m.Ctx == nil {
		return empty, false, merr.WrapErrServiceNotReadyMsg("global stats metadata has not been recovered")
	}
	if err := m.Ctx.Err(); err != nil {
		return empty, false, err
	}
	current := m.globalStats.get(update.Key)
	if current != nil && current.Main != update.InputMain {
		// An applied or superseded plan must not replace a newer baseline.
		return model.GlobalStatsRef{Key: current.Key, Version: current.Version}, false, nil
	}
	if m.MetaStore != nil {
		collection := m.GetCollection(update.Key.CollectionID)
		if !collection.IsCreated() {
			return empty, false, merr.WrapErrDataIntegrityMsg("global stats compaction scope was dropped")
		}
	}
	if current == nil {
		return empty, false, merr.WrapErrDataIntegrityMsg("global stats compaction instance no longer exists")
	}
	next, actions, err := prepareGlobalStatsCompaction(current, update)
	if err != nil {
		return empty, false, err
	}
	ref := model.GlobalStatsRef{Key: next.Key, Version: next.Version}
	if err := ctx.Err(); err != nil {
		return empty, false, err
	}
	if err := m.Catalog.Update(ctx, actions...); err != nil {
		return empty, false, err
	}
	m.globalStats.put(next)
	changed = true
	return ref, true, nil
}

func prepareGlobalStatsCompaction(current *model.GlobalStatsInfo, update *model.GlobalStatsCompactionUpdate) (*model.GlobalStatsInfo, []metastore.UpdateAction, error) {
	next := *current
	next.Partitions = slices.Clone(current.Partitions)
	owners := make(map[metastore.GlobalStatsOwner]map[int64][]int64)
	ownerDmlTs := make(map[metastore.GlobalStatsOwner]uint64)
	if next.Version == math.MaxInt64 {
		return nil, nil, merr.WrapErrServiceInternalMsg("global stats version exhausted")
	}
	if next.MainDmlTs != update.MainDmlTs {
		return nil, nil, merr.WrapErrDataIntegrityMsg("global stats compaction input main DML timestamp changed")
	}
	if !typeutil.NewSet(next.Drops...).Contain(update.InputDrops...) {
		return nil, nil, merr.WrapErrDataIntegrityMsg("global stats compaction drop disappeared")
	}
	// Preserve the task snapshot even if a later truncate has already advanced the head.
	if !model.GlobalStatsAfterTruncate(next.MainDmlTs, update.TruncateTT) {
		next.MainDmlTs = 0
	}
	partitionIndex := make(map[int64]int, len(next.Partitions))
	for i, p := range next.Partitions {
		partitionIndex[p.PartitionID] = i
	}
	for _, input := range update.Partitions {
		i, ok := partitionIndex[input.PartitionID]
		if !ok {
			return nil, nil, merr.WrapErrDataIntegrityMsg("global stats compaction partition disappeared")
		}
		partition := &next.Partitions[i]
		if partition.Main != input.InputMain {
			return nil, nil, merr.WrapErrDataIntegrityMsg("global stats compaction partition main changed")
		}
		selected := make(map[int64]bool, len(input.InputDiffs))
		for _, diff := range input.InputDiffs {
			if input.OutputMain != 0 && model.GlobalStatsAfterTruncate(diff.DmlTs, update.TruncateTT) {
				next.MainDmlTs = max(next.MainDmlTs, diff.DmlTs)
			}
			for _, id := range diff.FileIDs {
				selected[id] = true
			}
		}
		var remaining model.GlobalStatsDiffs
		for kind, bucket := range partition.Diffs {
			for ownerID, diff := range bucket {
				count := 0
				for _, fileID := range diff.FileIDs {
					if selected[fileID] {
						count++
					}
				}
				if count == 0 {
					remaining.Add(kind, ownerID, diff)
					continue
				}
				if count != len(diff.FileIDs) {
					return nil, nil, merr.WrapErrDataIntegrityMsg("global stats compaction splits an owner contribution")
				}
				for _, fileID := range diff.FileIDs {
					delete(selected, fileID)
				}
				owners[metastore.GlobalStatsOwner{Key: next.Key, Type: kind, OwnerID: ownerID}] = nil
			}
		}
		if len(selected) != 0 {
			return nil, nil, merr.WrapErrDataIntegrityMsg("global stats compaction input disappeared")
		}
		partition.Main = input.OutputMain
		partition.Diffs = remaining
	}
	// A newly dropped partition keeps its updated main so the retained marker
	// subtracts exactly what this task incorporated into the channel baseline.
	next.Partitions = slices.DeleteFunc(next.Partitions, func(p model.GlobalStatsPartition) bool {
		if p.Main != 0 || len(p.Diffs) != 0 {
			return false
		}
		delete(partitionIndex, p.PartitionID)
		return true
	})
	next.Drops = slices.DeleteFunc(slices.Clone(next.Drops), func(id int64) bool {
		_, retained := partitionIndex[id]
		return !retained
	})
	// Only affected owner KVs need rebuilding if another partition still uses them.
	for _, p := range next.Partitions {
		for kind, bucket := range p.Diffs {
			for id, diff := range bucket {
				owner := metastore.GlobalStatsOwner{Key: next.Key, Type: kind, OwnerID: id}
				retained, changed := owners[owner]
				if !changed {
					continue
				}
				if retained == nil {
					retained = make(map[int64][]int64)
					owners[owner] = retained
				}
				retained[p.PartitionID] = diff.FileIDs
				ownerDmlTs[owner] = diff.DmlTs
			}
		}
	}
	next.Main = update.OutputMain
	next.LastCompactionTime = time.Now().Unix()
	next.Version++
	actions := []metastore.UpdateAction{metastore.SaveGlobalStatsInfo(&next), metastore.SaveGlobalStatsDrops(next.Key, next.Drops)}
	for owner, partitions := range owners {
		if partitions == nil {
			actions = append(actions, metastore.DropGlobalStatsDiff(owner))
		} else {
			actions = append(actions, metastore.SaveGlobalStatsDiff(owner, partitions, ownerDmlTs[owner]))
		}
	}
	actions = append(actions, metastore.SaveGlobalStatsVersion(model.GlobalStatsRef{Key: next.Key, Version: next.Version}))
	return &next, actions, next.Validate()
}

// GlobalStatsCompactionCandidates borrows immutable Infos; callers must not modify them.
// The selector checks owner eligibility and trigger thresholds.
func (m *Meta) GlobalStatsCompactionCandidates() []*model.GlobalStatsInfo {
	m.globalStatsMu.RLock()
	defer m.globalStatsMu.RUnlock()
	var candidates []*model.GlobalStatsInfo
	if m.globalStats == nil {
		return nil
	}
	for info := range m.globalStats.all() {
		if len(info.Drops) == 0 && !slices.ContainsFunc(info.Partitions, func(p model.GlobalStatsPartition) bool { return len(p.Diffs) != 0 }) {
			continue
		}
		collection := m.GetCollection(info.Key.CollectionID)
		if collection.IsCreated() && !HasPendingTruncate(info.Key.CollectionID) && !IsCollectionTruncating(collection.Properties) {
			candidates = append(candidates, info)
		}
	}
	return candidates
}

// IsCurrentGlobalStatsMain allows concurrent appends but excludes work already consolidated.
func (m *Meta) IsCurrentGlobalStatsMain(info *model.GlobalStatsInfo) bool {
	m.globalStatsMu.RLock()
	defer m.globalStatsMu.RUnlock()
	current := m.globalStats.get(info.Key)
	return current != nil && current.Main == info.Main
}

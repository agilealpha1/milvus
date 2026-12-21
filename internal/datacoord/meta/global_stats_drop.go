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

	"github.com/milvus-io/milvus/internal/metastore"
	"github.com/milvus-io/milvus/internal/metastore/model"
	"github.com/milvus-io/milvus/pkg/v3/proto/etcdpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// CommitPartitionDrop joins the RootCoord marker with every affected Global.
// RootCoord holds its metadata lock; publish installs its view under globalStatsMu too.
func (m *Meta) CommitPartitionDrop(ctx context.Context, partition *model.Partition, publish func()) error {
	m.globalStatsMu.Lock()
	defer m.globalStatsMu.Unlock()
	if partition == nil || partition.State != etcdpb.PartitionState_PartitionDropping {
		return merr.WrapErrServiceInternalMsg("global partition drop requires a Dropping partition")
	}
	var actions []metastore.UpdateAction
	var infos []*model.GlobalStatsInfo
	if m.globalStats != nil {
		for current := range m.globalStats.byCollection[partition.CollectionID].all() {
			if slices.Contains(current.Drops, partition.PartitionID) {
				continue
			}
			drops := slices.Clone(current.Drops)
			if slices.ContainsFunc(current.Partitions, func(p model.GlobalStatsPartition) bool { return p.PartitionID == partition.PartitionID }) {
				drops = append(drops, partition.PartitionID)
			}
			next, edits, err := m.prunePartitionCoverage(current, drops, func(id int64) bool { return id == partition.PartitionID })
			if err != nil {
				return err
			}
			if next == nil {
				continue
			}
			actions = append(actions, edits...)
			infos = append(infos, next)
		}
	}
	actions = append(actions, metastore.SavePartition(partition))
	if err := m.Catalog.Update(ctx, actions...); err != nil {
		return err
	}
	if len(infos) > 0 {
		m.globalStats.publish(infos, actions)
	}
	if publish != nil {
		publish()
	}
	return nil
}

func withGlobalStatsDrops(current *model.GlobalStatsInfo, drops []int64) (*model.GlobalStatsInfo, error) {
	if current.Version == math.MaxInt64 {
		return nil, merr.WrapErrServiceInternalMsg("global stats version exhausted")
	}
	next := *current
	slices.Sort(drops)
	next.Drops = drops
	next.Version++
	return &next, next.Validate()
}

// RootCoord's CollectionSource is recovered before DataCoord. Calibration uses
// all Created partitions, never QueryCoord's selectively loaded partitions.
func (m *Meta) reconcileGlobalStatsDrops(ctx context.Context) error {
	var actions []metastore.UpdateAction
	var infos []*model.GlobalStatsInfo
	for current := range m.globalStats.all() {
		collection := m.GetCollection(current.Key.CollectionID)
		if !collection.IsCreated() {
			// Whole-collection deletion follows the existing collection GC path.
			continue
		}
		var drops []int64
		for _, partition := range current.Partitions {
			if !slices.Contains(collection.Partitions, partition.PartitionID) {
				drops = append(drops, partition.PartitionID)
			}
		}
		slices.Sort(drops)
		next, edits, err := m.prunePartitionCoverage(current, drops, func(id int64) bool { return !slices.Contains(collection.Partitions, id) })
		if err != nil {
			return err
		}
		if next == nil {
			continue
		}
		actions = append(actions, edits...)
		infos = append(infos, next)
	}
	if len(infos) == 0 {
		return nil
	}
	if err := m.Catalog.Update(ctx, actions...); err != nil {
		return err
	}
	m.globalStats.publish(infos, actions)
	return nil
}

func (m *Meta) prunePartitionCoverage(current *model.GlobalStatsInfo, drops []int64, dropped func(int64) bool) (*model.GlobalStatsInfo, []metastore.UpdateAction, error) {
	var edits []metastore.UpdateAction
	for id := range m.globalStats.merged[current.Key] {
		segment := m.Segments.GetSegment(id)
		if segment == nil || dropped(segment.GetPartitionID()) {
			edits = append(edits, metastore.DropGlobalStatsMerged(current.Key, id))
		}
	}
	if len(edits) == 0 && slices.Equal(drops, current.Drops) {
		return nil, nil, nil
	}
	next, err := withGlobalStatsDrops(current, drops)
	if err != nil {
		return nil, nil, err
	}
	if !slices.Equal(current.Drops, drops) {
		edits = append(edits, metastore.SaveGlobalStatsDrops(next.Key, drops))
	}
	edits = append(edits, metastore.SaveGlobalStatsVersion(model.GlobalStatsRef{Key: next.Key, Version: next.Version}))
	return next, edits, nil
}

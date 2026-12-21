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

package compaction

import (
	"context"
	"slices"
	"testing"
	"time"

	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/datacoord/allocator"
	"github.com/milvus-io/milvus/internal/datacoord/compaction/policy"
	ctask "github.com/milvus-io/milvus/internal/datacoord/compaction/task"
	"github.com/milvus-io/milvus/internal/datacoord/compaction/view"
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	"github.com/milvus-io/milvus/internal/metastore"
	"github.com/milvus-io/milvus/internal/metastore/kv/datacoord"
	"github.com/milvus-io/milvus/internal/metastore/model"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/etcdpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

func TestGlobalStatsCompactionTrigger(t *testing.T) {
	paramtable.Init()
	cfg := &paramtable.Get().DataCoordCfg
	for _, tc := range []struct {
		name        string
		key         string
		value       string
		partition   int64
		failEnqueue bool
		persisted   bool
	}{
		{name: "count refresh", key: cfg.GlobalStatsCompactionMaxDiffNum.Key, value: "3", partition: 20},
		{name: "interval refresh selects channel", key: cfg.GlobalStatsCompactionMaxInterval.Key, value: "15", partition: 21},
		{name: "retry failed enqueue", key: cfg.GlobalStatsCompactionMaxDiffNum.Key, value: "3", partition: 20, failEnqueue: true},
		{name: "retry lost enqueue response", key: cfg.GlobalStatsCompactionMaxDiffNum.Key, value: "3", partition: 20, failEnqueue: true, persisted: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			for key, value := range map[string]string{cfg.EnableAutoCompaction.Key: "true", cfg.GlobalStatsCompactionMaxDiffNum.Key: "4", cfg.GlobalStatsCompactionMaxInterval.Key: "3600"} {
				old := paramtable.GetBaseTable().Get(key)
				require.NoError(t, paramtable.Get().Save(key, value))
				t.Cleanup(func() { require.NoError(t, paramtable.Get().Save(key, old)) })
			}
			kv := meta.NewMetaMemoryKV()
			catalog := datacoord.NewCatalog(kv, "")
			key := model.GlobalStatsKey{CollectionID: 10, VChannel: "channel", FieldID: 100, GlobalID: 1}
			info := &model.GlobalStatsInfo{Key: key, Format: "map", Version: 1, LastCompactionTime: time.Now().Add(-20 * time.Second).Unix(), Partitions: []model.GlobalStatsPartition{
				{PartitionID: 20, Diffs: model.GlobalStatsDiffs{model.GlobalStatsCompaction: {int64(295191302): {FileIDs: []int64{int64(295191302)}}}, model.GlobalStatsSegment: {int64(2292282492): {FileIDs: []int64{int64(2292282492)}}}}},
				{PartitionID: 21, Diffs: model.GlobalStatsDiffs{model.GlobalStatsSegment: {int64(4288308202): {FileIDs: []int64{int64(4288308202)}}}}},
			}}

			info.TruncateTT = 100
			for _, p := range info.Partitions {
				for _, bucket := range p.Diffs {
					for id, diff := range bucket {
						diff.DmlTs = 101
						bucket[id] = diff
					}
				}
			}
			info.Partitions[0].Diffs.Add(model.GlobalStatsCompaction, 800, model.GlobalStatsDiff{FileIDs: []int64{800}})
			info.Partitions[0].Diffs.Add(model.GlobalStatsCompaction, 801, model.GlobalStatsDiff{FileIDs: []int64{801}, DmlTs: 200})
			require.NoError(t, catalog.Update(ctx, meta.GlobalStatsSnapshotActions(info)...))
			store := meta.NewMetaStoreWithCollections(catalog, 10)
			store.PutCollection(&meta.CollectionInfo{ID: 10, Partitions: []int64{20, 21}})
			mt, err := meta.NewMeta(ctx, catalog, nil, store, nil, meta.NoDomainMetas)
			require.NoError(t, err)
			t.Cleanup(mt.CloseManifestCommitExecutor)
			mt.MetaStore.PutCollection(&meta.CollectionInfo{ID: 10, State: etcdpb.CollectionState_CollectionCreated, Partitions: []int64{20, 21}})
			taskMeta, err := ctask.NewCompactionTaskMeta(ctx, catalog)
			require.NoError(t, err)
			require.NoError(t, taskMeta.SaveCompactionTask(ctx, &datapb.CompactionTask{
				PlanID: 295191302, TriggerID: 7, CollectionID: 10, PartitionID: 20, Channel: "channel",
				Type: datapb.CompactionType_MixCompaction, State: datapb.CompactionTaskState_completed,
				TerminalState: datapb.CompactionTaskState_completed, InputSegments: []int64{90},
			}))
			inspector := NewMockCompactionInspector(t)
			full := false
			inspector.EXPECT().isFull().RunAndReturn(func() bool { return full }).Maybe()
			alloc := allocator.NewMockAllocator(t)
			nextID := int64(100)
			alloc.EXPECT().AllocN(mock.Anything).RunAndReturn(func(count int64) (int64, int64, error) {
				begin := nextID
				nextID += count
				return begin, nextID, nil
			}).Maybe()
			var attempts []*datapb.CompactionTask
			failNext := tc.failEnqueue
			inspector.EXPECT().EnqueueCompaction(mock.Anything).RunAndReturn(func(task *datapb.CompactionTask) error {
				attempts = append(attempts, proto.Clone(task).(*datapb.CompactionTask))
				if !failNext || tc.persisted {
					require.NoError(t, taskMeta.SaveCompactionTask(ctx, task))
				}
				if failNext {
					failNext = false
					return merr.WrapErrServiceUnavailableMsg("injected enqueue failure")
				}
				return nil
			}).Maybe()
			m := &CompactionTriggerManager{meta: mt, compactionTaskMeta: taskMeta, inspector: inspector, allocator: alloc}
			m.triggerGlobalStatsCompactions(ctx)
			require.Empty(t, attempts)
			require.NoError(t, paramtable.Get().Save(tc.key, tc.value))
			full = true
			m.triggerGlobalStatsCompactions(ctx)
			require.Empty(t, attempts)
			full = false
			require.NoError(t, paramtable.Get().Save(cfg.EnableAutoCompaction.Key, "false"))
			m.triggerGlobalStatsCompactions(ctx)
			require.Empty(t, attempts)
			require.NoError(t, paramtable.Get().Save(cfg.EnableAutoCompaction.Key, "true"))
			m.triggerGlobalStatsCompactions(ctx)
			require.Len(t, attempts, 1)
			require.Zero(t, attempts[0].PartitionID)
			require.Len(t, attempts[0].GetGlobalStatsCompaction().GetPartitions(), 2)
			plan := attempts[0].GetGlobalStatsCompaction()
			var files []int64
			timestamps := make(map[int64]uint64)
			for _, diff := range plan.Partitions[0].InputDiffs {
				files = append(files, diff.FileIds...)
				for _, id := range diff.FileIds {
					timestamps[id] = diff.DmlTs
				}
			}
			require.Contains(t, files, int64(295191302))
			require.Contains(t, files, int64(800))
			require.Contains(t, files, int64(801))
			require.EqualValues(t, 0, timestamps[800])
			require.EqualValues(t, 101, timestamps[295191302])
			_, err = model.GlobalStatsCompactionFromProto(attempts[0].PlanID, attempts[0].Channel, plan)
			require.NoError(t, err)
			require.Equal(t, datapb.CompactionType_GlobalStatsCompaction, attempts[0].Type)
			m.triggerGlobalStatsCompactions(ctx)
			expected := 1
			if tc.failEnqueue {
				expected++
				require.Len(t, attempts, expected)
				require.True(t, proto.Equal(attempts[0], attempts[1]), "retry retains plan and output identity")
			}
			require.Empty(t, m.globalStatsPending)
			// Recovered tasks reserve the whole Global, including its other partition.
			m.compactionTaskMeta, err = ctask.NewCompactionTaskMeta(ctx, catalog)
			require.NoError(t, err)
			require.NoError(t, paramtable.Get().Save(cfg.GlobalStatsCompactionMaxDiffNum.Key, "1"))
			m.triggerGlobalStatsCompactions(ctx)
			require.Len(t, attempts, expected)
		})
	}
}

func TestGlobalStatsDiffDoesNotRetainTask(t *testing.T) {
	paramtable.Init()
	for _, recoveryCleanup := range []bool{false, true} {
		name := "cleaned task GC"
		if recoveryCleanup {
			name = "failed recovery cleanup"
		}
		t.Run(name, func(t *testing.T) {
			ctx := t.Context()
			kv := meta.NewMetaMemoryKV()
			catalog := datacoord.NewCatalog(kv, "")
			info := &model.GlobalStatsInfo{
				Key:    model.GlobalStatsKey{CollectionID: 10, VChannel: "channel", FieldID: 100, GlobalID: 1},
				Format: "map", Version: 1,
				Partitions: []model.GlobalStatsPartition{{PartitionID: 20, Diffs: model.GlobalStatsDiffs{model.GlobalStatsCompaction: {9: {FileIDs: []int64{90, 91}}}}}},
			}
			require.NoError(t, catalog.Update(ctx, meta.GlobalStatsSnapshotActions(info)...))
			store := meta.NewMetaStoreWithCollections(catalog, 10)
			store.PutCollection(&meta.CollectionInfo{ID: 10, Partitions: []int64{20, 21}})
			mt, err := meta.NewMeta(ctx, catalog, nil, store, nil, meta.NoDomainMetas)
			require.NoError(t, err)
			t.Cleanup(mt.CloseManifestCommitExecutor)
			mt.MetaStore.PutCollection(&meta.CollectionInfo{ID: 10, State: etcdpb.CollectionState_CollectionCreated, Partitions: []int64{20}})
			tasks, err := ctask.NewCompactionTaskMeta(ctx, catalog)
			require.NoError(t, err)
			owner := &datapb.CompactionTask{
				PlanID: 9, TriggerID: 7, CollectionID: 10, PartitionID: 20, Channel: "channel",
				Type: datapb.CompactionType_MixCompaction, State: datapb.CompactionTaskState_cleaned,
				TerminalState: datapb.CompactionTaskState_failed, EndTime: 1,
			}
			if recoveryCleanup {
				owner.State = datapb.CompactionTaskState_executing
				owner.TerminalState = datapb.CompactionTaskState_unknown
			}
			require.NoError(t, tasks.SaveCompactionTask(ctx, owner))
			inspector := &Inspector{meta: mt, compactionTaskMeta: tasks}
			if recoveryCleanup {
				require.Nil(t, mt.SelectGlobalStatsCompactionInputs(info, 1, 0, tasks.GetCompactionTask))
				inspector.stopWg.Add(1)
				inspector.cleanupFailedCompactionTasks([]*datapb.CompactionTask{owner})
			} else {
				require.NotNil(t, mt.SelectGlobalStatsCompactionInputs(info, 1, 0, tasks.GetCompactionTask))
				inspector.cleanCompactionTaskMeta()
			}
			require.Nil(t, tasks.GetCompactionTask(owner.PlanID))
			reloaded, err := ctask.NewCompactionTaskMeta(ctx, catalog)
			require.NoError(t, err)
			require.Nil(t, reloaded.GetCompactionTask(owner.PlanID), "task removal must be durable despite the diff")
			heads, err := metastore.ListGlobalStats(ctx, catalog)
			require.NoError(t, err)
			require.Equal(t, []*model.GlobalStatsInfo{info}, heads, "task cleanup must not retract the contribution")
			selected := mt.SelectGlobalStatsCompactionInputs(heads[0], 1, 0, reloaded.GetCompactionTask)
			require.NotNil(t, selected)
			require.Equal(t, []int64{90, 91}, selected.Partitions[0].DiffFiles())
			_, applied, err := mt.ApplyGlobalStatsCompaction(ctx, &model.GlobalStatsCompactionUpdate{
				Key: info.Key, OperationID: 100, OutputMain: 101,
				Partitions: []model.GlobalStatsCompactionPartition{{PartitionID: 20, InputDiffs: slices.Collect(selected.Partitions[0].Diffs.Resources()), OutputMain: 102}},
			})
			require.NoError(t, err)
			require.True(t, applied)
			heads, err = metastore.ListGlobalStats(ctx, catalog)
			require.NoError(t, err)
			require.Len(t, heads, 1)
			require.EqualValues(t, 2, heads[0].Version)
			require.EqualValues(t, 101, heads[0].Main)
			require.Empty(t, heads[0].Partitions[0].Diffs)
		})
	}
}

func TestClusteringRejectsGlobalStats(t *testing.T) {
	ctx := t.Context()
	collection := &meta.CollectionInfo{ID: 10, Schema: &schemapb.CollectionSchema{
		Functions: []*schemapb.FunctionSchema{{Type: schemapb.FunctionType_BM25}},
	}}
	handler := meta.NewNMockHandler(t)
	handler.EXPECT().GetCollection(mock.Anything, int64(10)).Return(collection, nil)
	clusteringPolicy := policy.NewClusteringCompactionPolicy(nil, nil, nil, nil, handler)
	// No Global head, clustering key, allocator or scheduler is needed to reject.
	views, id, err := clusteringPolicy.TriggerOneCollection(ctx, 10, false)
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	require.Empty(t, views)
	require.Zero(t, id)
	manager := &CompactionTriggerManager{handler: handler, clusteringPolicy: clusteringPolicy}
	id, err = manager.ManualTrigger(ctx, &milvuspb.ManualCompactionRequest{CollectionID: 10, MajorCompaction: true})
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	require.Zero(t, id)
	require.Equal(t, merr.Code(merr.ErrServiceUnimplemented), merr.Status(err).GetCode())
	require.False(t, merr.Status(err).GetRetriable())
	// A queued view must recheck the schema before allocating IDs or creating a task.
	manager.SubmitClusteringViewToScheduler(ctx, &policy.ClusteringSegmentsView{
		Label: &view.CompactionGroupLabel{CollectionID: 10},
	})
	// New admission rejects BM25. Recovery must still reconcile a pre-upgrade group.
	mt := ctask.NewMockCompactionMeta(t)
	inspector := &Inspector{meta: mt}
	plan := &datapb.CompactionTask{
		Type: datapb.CompactionType_ClusteringCompaction, Schema: collection.Schema,
		PlanID: 10, InputSegments: []int64{1}, State: datapb.CompactionTaskState_executing,
	}
	task, err := inspector.admitCompactionTask(plan)
	require.ErrorIs(t, err, merr.ErrServiceUnimplemented)
	require.Nil(t, task)
	mt.EXPECT().GetCompactionChangeGroup(plan).Return(&model.SegmentChangeGroup{GroupID: 10, NewSegmentIDs: []int64{2}}, nil).Once()
	mt.EXPECT().SetSegmentsCompacting(mock.Anything, plan.InputSegments, true).Once()
	task, err = inspector.recoverCompactionTask(plan)
	require.NoError(t, err)
	require.Equal(t, datapb.CompactionTaskState_indexing, task.GetTaskProto().GetState())
	require.Equal(t, []int64{2}, task.GetTaskProto().GetResultSegments())
}

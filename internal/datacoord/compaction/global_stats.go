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
	"time"

	"github.com/milvus-io/milvus/internal/metastore/model"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

// Called by the single compaction trigger loop. Persisted tasks, including
// tasks recovered before queue admission, reserve their Global until terminal.
func (m *CompactionTriggerManager) triggerGlobalStatsCompactions(ctx context.Context) {
	cfg := &paramtable.Get().DataCoordCfg
	if !cfg.EnableAutoCompaction.GetAsBool() || m.inspector.isFull() {
		return
	}
	if m.globalStatsPending == nil {
		m.globalStatsPending = make(map[model.GlobalStatsKey]*datapb.CompactionTask)
	}
	for key, task := range m.globalStatsPending {
		if m.inspector.isFull() {
			return
		}
		if err := m.inspector.EnqueueCompaction(task); err == nil {
			delete(m.globalStatsPending, key)
		}
	}
	candidates := m.meta.GlobalStatsCompactionCandidates()
	if len(candidates) == 0 {
		return
	}
	active := m.compactionTaskMeta.ActiveGlobalStatsCompactions()
	for key := range m.globalStatsPending {
		active[key] = true
	}
	maxDiffNum := cfg.GlobalStatsCompactionMaxDiffNum.GetAsInt()
	compactBefore := time.Now().Add(-cfg.GlobalStatsCompactionMaxInterval.GetAsDuration(time.Second)).Unix()
	for _, info := range candidates {
		if active[info.Key] || m.inspector.isFull() {
			continue
		}
		info = m.meta.SelectGlobalStatsCompactionInputs(info, maxDiffNum, compactBefore, m.compactionTaskMeta.GetCompactionTask)
		// A previous task can publish its main and finish between the candidate and task snapshots.
		if info == nil || !m.meta.IsCurrentGlobalStatsMain(info) {
			continue
		}
		id, end, err := m.allocator.AllocN(int64(len(info.Partitions)) + 2)
		if err != nil {
			mlog.Warn(ctx, "allocate global stats compaction failed", mlog.Err(err))
			return
		}
		plan := &datapb.GlobalStatsCompactionPlan{CollectionId: info.Key.CollectionID, FieldId: info.Key.FieldID, GlobalId: info.Key.GlobalID, InputMain: info.Main, InputDrops: slices.Clone(info.Drops), PreAllocatedFileIds: &datapb.IDRange{Begin: id + 1, End: end}, TruncateTt: info.TruncateTT, MainDmlTs: info.MainDmlTs}
		for _, p := range info.Partitions {
			input := &datapb.GlobalStatsCompactionPartition{PartitionId: p.PartitionID, InputMain: p.Main}
			input.InputDiffs = p.Diffs.IntoProto()
			plan.Partitions = append(plan.Partitions, input)
		}
		task := &datapb.CompactionTask{PlanID: id, TriggerID: id, CollectionID: info.Key.CollectionID, Channel: info.Key.VChannel, Type: datapb.CompactionType_GlobalStatsCompaction, State: datapb.CompactionTaskState_pipelining, StartTime: time.Now().Unix(), GlobalStatsCompaction: plan}
		m.globalStatsPending[info.Key] = task
		if err := m.inspector.EnqueueCompaction(task); err != nil {
			mlog.Warn(ctx, "enqueue global stats compaction failed", mlog.Err(err))
		} else {
			delete(m.globalStatsPending, info.Key)
		}
	}
}

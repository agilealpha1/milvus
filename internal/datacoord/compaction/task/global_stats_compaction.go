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

package task

import (
	"context"

	"github.com/cockroachdb/errors"

	"github.com/milvus-io/milvus/internal/compaction"
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	"github.com/milvus-io/milvus/internal/datacoord/session"
	"github.com/milvus-io/milvus/internal/datacoord/taskresource"
	"github.com/milvus-io/milvus/internal/metastore/model"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Global Stats shares the Mix task slot budget and lifecycle without locking segments.
type GlobalStatsCompactionTask struct{ *MixCompactionTask }

func NewGlobalStatsCompactionTask(t *datapb.CompactionTask, mt *meta.Meta, tasks *CompactionTaskMeta) *GlobalStatsCompactionTask {
	return &GlobalStatsCompactionTask{NewMixCompactionTask(t, nil, mt, tasks, nil)}
}

func (t *GlobalStatsCompactionTask) GetTaskResource() taskcommon.Resource {
	// Plans contain file IDs without sizes. Use the Mix budget for unknown input.
	return taskresource.MixCompaction(0, 0, 0, nil, false)
}

func (t *GlobalStatsCompactionTask) BuildCompactionRequest() (*datapb.CompactionPlan, error) {
	params, err := compaction.GenerateJSONParams(nil)
	if err != nil {
		return nil, err
	}
	task := t.GetTaskProto()
	return &datapb.CompactionPlan{PlanID: task.GetPlanID(), Type: task.GetType(), Channel: task.GetChannel(), SlotUsage: t.GetSlotUsage(), JsonParams: params, GlobalStatsCompaction: task.GetGlobalStatsCompaction()}, nil
}

func (t *GlobalStatsCompactionTask) CreateTaskOnWorker(nodeID int64, cluster session.Cluster, resource taskcommon.Resource) {
	plan, err := t.BuildCompactionRequest()
	if err != nil {
		_ = t.UpdateAndSaveTaskMeta(SetState(datapb.CompactionTaskState_failed), setFailReason(err.Error()))
		return
	}
	// Persist assignment before the RPC: an uncertain create is resolved by
	// polling this worker, including an already-enqueued duplicate plan.
	if err = t.UpdateAndSaveTaskMeta(SetState(datapb.CompactionTaskState_executing), SetNodeID(nodeID)); err != nil {
		mlog.Warn(context.TODO(), "persist global stats assignment failed", mlog.Err(err))
		return
	}
	if err = cluster.CreateCompaction(nodeID, plan, t.GetTaskProto().GetCollectionID(), resource); err != nil {
		mlog.Warn(context.TODO(), "submit global stats compaction response uncertain", mlog.Err(err))
	}
}

func (t *GlobalStatsCompactionTask) QueryTaskOnWorker(cluster session.Cluster) {
	result, err := cluster.QueryCompaction(t.GetTaskProto().GetNodeID(), &datapb.CompactionStateRequest{PlanID: t.GetTaskID()})
	if err != nil || result == nil {
		if errors.Is(err, merr.ErrCompactionResultNotFound) || errors.Is(err, merr.ErrNodeNotFound) {
			// The mains may already be published. Let the trigger replan with fresh file IDs.
			if saveErr := t.UpdateAndSaveTaskMeta(SetState(datapb.CompactionTaskState_failed), setFailReason(err.Error())); saveErr != nil {
				mlog.Warn(context.TODO(), "persist lost global stats task failed", mlog.Err(saveErr))
			}
		}
		return
	}

	if result.GetState() == datapb.CompactionTaskState_failed || result.GetState() == datapb.CompactionTaskState_timeout {
		if err = t.UpdateAndSaveTaskMeta(SetState(datapb.CompactionTaskState_failed), setFailReason(compactionFailReason(result))); err != nil {
			mlog.Warn(context.TODO(), "persist failed global stats compaction failed", mlog.Err(err))
		}
		return
	}
	if result.GetState() != datapb.CompactionTaskState_completed {
		return
	}

	input := t.GetTaskProto().GetGlobalStatsCompaction()
	update, err := model.GlobalStatsCompactionResultFromProto(t.GetTaskID(), t.GetTaskProto().GetChannel(), input, result)
	if err != nil {
		_ = t.UpdateAndSaveTaskMeta(SetState(datapb.CompactionTaskState_failed), setFailReason(err.Error()))
		return
	}
	if _, _, err := t.Meta.(*meta.Meta).ApplyGlobalStatsCompaction(context.TODO(), update); err != nil {
		mlog.Warn(context.TODO(), "publish global stats compaction failed", mlog.Err(err))
		if !merr.IsRetryableErr(err) {
			_ = t.UpdateAndSaveTaskMeta(SetState(datapb.CompactionTaskState_failed), setFailReason(err.Error()))
		}
		return
	}
	if err := t.UpdateAndSaveTaskMeta(SetState(datapb.CompactionTaskState_meta_saved)); err != nil {
		mlog.Warn(context.TODO(), "save global stats compaction meta_saved state failed", mlog.Err(err))
		return
	}
	t.Process()
}

func (t *GlobalStatsCompactionTask) Process() bool {
	switch t.GetTaskProto().GetState() {
	case datapb.CompactionTaskState_meta_saved:
		return t.UpdateAndSaveTaskMeta(SetState(datapb.CompactionTaskState_completed)) == nil
	case datapb.CompactionTaskState_completed, datapb.CompactionTaskState_failed, datapb.CompactionTaskState_timeout, datapb.CompactionTaskState_cleaned:
		return true
	}
	return false
}

func (t *GlobalStatsCompactionTask) Clean() bool {
	return t.UpdateAndSaveTaskMeta(SetState(datapb.CompactionTaskState_cleaned)) == nil
}

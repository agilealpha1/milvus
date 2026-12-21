package meta

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus/internal/metastore/model"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/storagev2/packed"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
)

func TestImportSortStatsFollowCommit(t *testing.T) {
	for _, decision := range []string{"commit", "rollback"} {
		t.Run(decision, func(t *testing.T) {
			ctx := t.Context()
			kv := newGlobalStatsTestKV()
			m := newGlobalStatsTestMeta(t, ctx, kv)
			key := globalStatsTestKey
			require.NoError(t, m.AddSegment(ctx, NewSegmentInfo(&datapb.SegmentInfo{
				ID: 1, CollectionID: 10, InsertChannel: key.VChannel, PartitionID: 20, Level: datapb.SegmentLevel_L1,
				State: commonpb.SegmentState_Flushed, IsImporting: true, NumOfRows: 2,
			})))
			plan := &datapb.CompactionTask{
				PlanID: 9, Type: datapb.CompactionType_SortCompaction, CollectionID: 10, PartitionID: 20,
				Channel: key.VChannel, InputSegments: []int64{1}, Schema: GlobalStatsTestSchema(100),
				PreAllocatedSegmentIDs: &datapb.IDRange{Begin: 2, End: 3},
			}
			result := &datapb.CompactionPlanResult{
				PlanID: 9, Segments: []*datapb.CompactionSegment{{
					SegmentID: 2, NumOfRows: 2,
					InsertLogs: []*datapb.FieldBinlog{{FieldID: 100, Binlogs: []*datapb.Binlog{{LogID: 51, EntriesNum: 2}}}},
				}},
				GlobalStats: []*datapb.GlobalStatsDelta{{FieldId: 100, Format: "map", FileIds: []int64{90}, TargetGlobalIds: []int64{1}}},
			}
			kv.failBefore = 1
			_, err := m.CompleteCompactionMutation(ctx, plan, result)
			require.Error(t, err)
			require.Empty(t, m.globalStats.imports)
			_, err = m.CompleteCompactionMutation(ctx, plan, result)
			require.NoError(t, err)
			for _, recovered := range []*Meta{m, newGlobalStatsTestMeta(t, ctx, kv)} {
				m = recovered
				require.True(t, m.Segments.GetSegment(2).GetIsImporting())
				require.False(t, segmentOwnerComplete(m.Segments.GetSegment(2)))
				require.Zero(t, m.globalStats.get(key).Version)
				require.Empty(t, projectedGlobal(t, m, key).LegacyPartitions)
				require.Empty(t, m.globalStats.merged[key])
				require.Equal(t, []int64{90}, m.globalStats.imports[2][100]["map"])
			}
			if decision == "rollback" {
				require.NoError(t, m.UpdateSegmentsInfo(ctx, UpdateStatusOperator(2, commonpb.SegmentState_Dropped)))
				m = newGlobalStatsTestMeta(t, ctx, kv)
				require.Zero(t, m.globalStats.get(key).Version)
				require.Empty(t, m.globalStats.imports)
				return
			}
			commit := []UpdateOperator{
				UpdateCommitTimestamp(1, 123), UpdateIsImporting(1, false),
				UpdateCommitTimestamp(2, 123), UpdateIsImporting(2, false),
			}
			kv.failBefore = 1
			require.Error(t, m.UpdateSegmentsInfo(ctx, commit...))
			require.True(t, m.Segments.GetSegment(2).GetIsImporting())
			require.Contains(t, m.globalStats.imports, int64(2))
			require.Zero(t, m.globalStats.get(key).Version)
			// Losing the commit response leaves the pre-commit receipt in memory only.
			kv.failAfter = 1
			require.Error(t, m.UpdateSegmentsInfo(ctx, commit...))
			require.Contains(t, m.globalStats.imports, int64(2))
			durable := newGlobalStatsTestMeta(t, ctx, kv)
			require.Empty(t, durable.globalStats.imports)
			require.EqualValues(t, 1, durable.globalStats.get(key).Version)
			require.NoError(t, m.UpdateSegmentsInfo(ctx, commit...))
			require.NoError(t, m.UpdateSegmentsInfo(ctx, commit...))
			for _, recovered := range []*Meta{m, newGlobalStatsTestMeta(t, ctx, kv)} {
				head := recovered.globalStats.get(key)
				require.Empty(t, recovered.globalStats.imports)
				require.False(t, recovered.Segments.GetSegment(2).GetIsImporting())
				require.EqualValues(t, 1, head.Version)
				require.Equal(t, map[int64]int64{2: 1}, recovered.globalStats.merged[key])
				candidates := recovered.SelectGlobalStatsCompactionInputs(head, 1, 0, nil)
				require.NotNil(t, candidates)
				require.Equal(t, []int64{90}, candidates.Partitions[0].Diffs[model.GlobalStatsSegment][2].FileIDs)
			}
		})
	}
}

func TestImportStatsBatchUsesFieldAndFormat(t *testing.T) {
	ctx := t.Context()
	kv := newGlobalStatsTestKV()
	m := newGlobalStatsTestMeta(t, ctx, kv, 101)
	key := globalStatsTestKey
	var commit []UpdateOperator
	for _, id := range []int64{1, 2, 3} {
		require.NoError(t, m.AddSegment(ctx, NewSegmentInfo(&datapb.SegmentInfo{
			ID: id, CollectionID: 10, InsertChannel: key.VChannel, PartitionID: 20, Level: datapb.SegmentLevel_L1,
			State: commonpb.SegmentState_Importing, IsImporting: true,
		})))
		deltas := []*datapb.GlobalStatsDelta{
			{FieldId: 100, Format: "map", FileIds: []int64{10 * id}},
			{FieldId: 101, Format: "map"},
		}
		if id == 3 {
			deltas[0].Format = "other"
		}
		require.NoError(t, m.UpdateSegmentsInfo(ctx, UpdateImportedRows(id, 1),
			UpdateBinlogsOperator(id, []*datapb.FieldBinlog{{FieldID: 100, Binlogs: []*datapb.Binlog{{LogID: 300 + id, EntriesNum: 1}}}}, nil, nil, nil),
			UpdateStatusOperator(id, commonpb.SegmentState_Flushed), UpdateImportStatsOperator(id, deltas)))
		commit = append(commit, UpdateCommitTimestamp(id, 123), UpdateIsImporting(id, false))
	}
	// An import dispatched before registration has no receipts. Its manifest is unavailable to Coord.
	require.NoError(t, m.AddSegment(ctx, NewSegmentInfo(&datapb.SegmentInfo{
		ID: 4, CollectionID: 10, InsertChannel: key.VChannel, PartitionID: 20, Level: datapb.SegmentLevel_L1,
		State: commonpb.SegmentState_Flushed, IsImporting: true, NumOfRows: 1, StorageVersion: storage.StorageV3,
		ManifestPath: packed.MarshalManifestPath("files/insert_log/10/20/4", 1),
	})))
	commit = append(commit, UpdateCommitTimestamp(4, 123), UpdateIsImporting(4, false))
	m = newGlobalStatsTestMeta(t, ctx, kv, 101)
	require.Len(t, m.globalStats.imports, 3)
	require.Empty(t, projectedGlobal(t, m, key).LegacyPartitions)
	// A replacement registered after the worker returned can use the same format.
	replacement, err := m.globalStats.newInstance(key, model.GlobalStatsFormatMap)
	require.NoError(t, err)
	m.globalStats.put(replacement)
	require.NoError(t, m.UpdateSegmentsInfo(ctx, commit...))
	for _, recovered := range []*Meta{m, newGlobalStatsTestMeta(t, ctx, kv, 101)} {
		head := recovered.globalStats.get(key)
		require.EqualValues(t, 1, head.Version)
		require.ElementsMatch(t, []int64{10, 20}, head.Partitions[0].DiffFiles())
		require.Equal(t, map[int64]int64{1: 1, 2: 1}, recovered.globalStats.merged[key])
		require.True(t, model.GlobalStatsCanServe(head.IntoProto()))
		require.Equal(t, []*viewpb.GlobalStatsLegacyPartition{{PartitionId: 20, SegmentIds: []int64{3, 4}}}, projectedGlobal(t, recovered, key).LegacyPartitions)
		rebuilt := recovered.globalStats.get(replacement.Key)
		require.Equal(t, head.Partitions, rebuilt.Partitions)
		require.Equal(t, projectedGlobal(t, recovered, key).LegacyPartitions, projectedGlobal(t, recovered, replacement.Key).LegacyPartitions)
		require.Equal(t, recovered.globalStats.merged[key], recovered.globalStats.merged[replacement.Key])
		other := key
		other.FieldID = 101
		require.Empty(t, recovered.globalStats.get(other).Partitions)
		require.Equal(t, []int64{4}, projectedGlobal(t, recovered, other).LegacyPartitions[0].SegmentIds)
		require.Equal(t, map[int64]int64{1: 1, 2: 1, 3: 1}, recovered.globalStats.merged[other])
		require.Empty(t, recovered.globalStats.imports)
	}
}

func TestGlobalStatsImportSubgroups(t *testing.T) {
	ctx := t.Context()
	kv := newGlobalStatsTestKV()
	m := newGlobalStatsTestMeta(t, ctx, kv)
	key := globalStatsTestKey
	for _, id := range []int64{1, 2, 3} {
		require.NoError(t, m.AddSegment(ctx, NewSegmentInfo(&datapb.SegmentInfo{
			ID: id, CollectionID: 10, PartitionID: 20, InsertChannel: key.VChannel,
			Level: datapb.SegmentLevel_L1, State: commonpb.SegmentState_Importing, IsImporting: true,
		})))
		require.NoError(t, m.UpdateSegmentsInfo(ctx, UpdateImportedRows(id, 1),
			UpdateBinlogsOperator(id, []*datapb.FieldBinlog{{FieldID: 100, Binlogs: []*datapb.Binlog{{LogID: 300 + id, EntriesNum: 1}}}}, nil, nil, nil),
			UpdateStatusOperator(id, commonpb.SegmentState_Flushed),
			UpdateImportStatsOperator(id, []*datapb.GlobalStatsDelta{{FieldId: 100, Format: "map", FileIds: []int64{10 * id}}})))
		g := &model.SegmentChangeGroup{
			GroupID: 100 + id, Source: model.SegmentChangeSourceImportJob,
			CollectionID: 10, VChannel: key.VChannel, SourceJobID: 90, NewSegmentIDs: []int64{id},
		}
		switch id {
		case 2:
			g.PreviousGroupID, g.SubgroupOrdinal = 101, 1
		case 3:
			g.SourceJobID = 91
		}
		_, staged, err := m.StageAdmittedChange(ctx, g, true)
		require.NoError(t, err)
		require.True(t, staged)
	}
	m = newGlobalStatsTestMeta(t, ctx, kv)
	require.Zero(t, m.globalStats.get(key).Version)
	require.Len(t, m.globalStats.imports, 3)
	require.NoError(t, m.UpdateSegmentsInfo(ctx, SetSegmentIsInvisible(1, true)))
	require.Len(t, m.globalStats.imports, 3, "updates of private members must preserve their receipts")
	require.NoError(t, m.AbortProducerChange(ctx, m.GetSegmentChangeGroup(ctx, 10, 103), "cancel import"))
	for _, id := range []int64{1, 2} {
		m = newGlobalStatsTestMeta(t, ctx, kv)
		require.Len(t, m.globalStats.imports, 3-int(id))
		g := m.GetSegmentChangeGroup(ctx, 10, 100+id).Clone()
		g.State = model.SegmentChangeStateReady
		require.NoError(t, m.UpdateSegmentChangeGroup(ctx, g))
		members := []int64{1, 2}[:id]
		view := &viewpb.DataViewOfCollection{
			CollectionId: 10, DataVersion: &viewpb.DataVersion{CompactVersion: id},
			Shards: []*viewpb.DataViewOfShard{{Vchannel: key.VChannel, Partitions: []*viewpb.DataViewOfPartition{{PartitionId: 20, SegmentIds: members}}}},
		}
		require.NoError(t, m.commitSegmentChangeGroup(ctx, g, 900, groupPublication{view: view}))
		require.Len(t, view.GlobalStatsLoadInfo, 1)
		require.Equal(t, id, view.GlobalStatsLoadInfo[0].Ref.Field.Version)
		require.Len(t, m.globalStats.get(key).Partitions[0].Diffs[model.GlobalStatsSegment], int(id))
	}
	m = newGlobalStatsTestMeta(t, ctx, kv)
	require.Empty(t, m.globalStats.imports)
	require.ElementsMatch(t, []int64{10, 20}, m.globalStats.get(key).Partitions[0].DiffFiles())
}

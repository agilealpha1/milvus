package datacoord

import (
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	"github.com/milvus-io/milvus/internal/metastore/model"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// A non-nil operator means a complete L1 final flush supplied deltas. Meta checks their segment scope under SegMu.
func globalStatsFlushOperator(req *datapb.SaveBinlogPathsRequest) (meta.UpdateOperator, error) {
	if len(req.GetGlobalStats()) == 0 {
		return nil, nil
	}
	if !req.GetFlushed() || req.GetDropped() || req.GetImporting() || !req.GetWithFullBinlogs() || req.GetSegLevel() != datapb.SegmentLevel_L1 {
		return nil, merr.WrapErrDataIntegrityMsg("global BM25 contributions require a complete L1 final flush")
	}
	update := &model.GlobalStatsUpdate{
		CollectionID: req.GetCollectionID(), VChannel: req.GetChannel(),
		Kind: model.GlobalStatsSegment, OperationID: req.GetSegmentID(), OutputSegmentIDs: []int64{req.GetSegmentID()},
	}
	for _, delta := range req.GetGlobalStats() {
		if delta.GetFormat() != model.GlobalStatsFormatMap {
			return nil, merr.WrapErrDataIntegrityMsg("unsupported BM25 flush diff format")
		}
		update.Deltas = append(update.Deltas, model.GlobalStatsDelta{
			PartitionID: req.GetPartitionID(), FieldID: delta.GetFieldId(),
			Format: delta.GetFormat(), FileIDs: delta.GetFileIds(),
		})
	}
	return meta.UpdateFlushGlobalStatsOperator(update)
}

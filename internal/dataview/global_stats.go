package dataview

import (
	"cmp"
	"context"
	"slices"

	"github.com/milvus-io/milvus/internal/metastore/model"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
)

// projectResources retains the legacy projector contract for users without
// Global stats; production captures membership and heads in one metadata read.
func (m *dataViewManager) projectResources(ctx context.Context, collectionID int64, previous *viewpb.DataViewOfCollection, project Projector) ([]LoadableSegment, []*viewpb.GlobalStatsInfo, error) {
	if m.globalStatsProjector != nil {
		return m.globalStatsProjector(ctx, collectionID, previous)
	}
	segments, err := project(ctx, collectionID, previous)
	return segments, nil, err
}

// HasGlobalStats checks registration without copying segment lists. Normal
// DataView updates advance the versions of already registered instances.
func (m *dataViewManager) HasGlobalStats(collectionID int64, heads []*model.GlobalStatsInfo) bool {
	state := m.getState(collectionID)
	if state == nil {
		return false
	}
	state.mu.Lock()
	infos := latestView(state).GetGlobalStatsLoadInfo()
	state.mu.Unlock()
	registered := make(map[model.GlobalStatsKey]struct{}, len(infos))
	for _, info := range infos {
		registered[model.GlobalStatsRefFromProto(info.GetRef()).Key] = struct{}{}
	}
	for _, head := range heads {
		if _, ok := registered[head.Key]; !ok {
			return false
		}
	}
	return true
}

// BindGlobalStats keeps one head per initialized field. Only serviceable
// heads get a load reference. Publication can proceed while coverage catches up.
func BindGlobalStats(view *viewpb.DataViewOfCollection, infos []*viewpb.GlobalStatsInfo) {
	candidates := slices.Clone(infos)
	// Global IDs order instances. Versions are local to each instance.
	slices.SortFunc(candidates, func(a, b *viewpb.GlobalStatsInfo) int {
		x, y := a.GetRef(), b.GetRef()
		return cmp.Or(cmp.Compare(x.GetVchannel(), y.GetVchannel()), cmp.Compare(x.GetField().GetFieldId(), y.GetField().GetFieldId()),
			cmp.Compare(y.GetField().GetGlobalId(), x.GetField().GetGlobalId()))
	})
	byChannel := make(map[string][]*viewpb.FieldGlobalStatsRef)
	view.GlobalStatsLoadInfo = nil
	for len(candidates) > 0 {
		ref := candidates[0].GetRef()
		channel, field := ref.GetVchannel(), ref.GetField().GetFieldId()
		end := 1
		for end < len(candidates) {
			next := candidates[end].GetRef()
			if next.GetVchannel() != channel || next.GetField().GetFieldId() != field {
				break
			}
			end++
		}
		group := candidates[:end]
		candidates = candidates[end:]
		// Prefer complete coverage even when a newer Global can use segment files.
		i := slices.IndexFunc(group, func(info *viewpb.GlobalStatsInfo) bool {
			return len(info.GetLegacyPartitions()) == 0 && model.GlobalStatsCanServe(info)
		})
		if i < 0 {
			i = slices.IndexFunc(group, model.GlobalStatsCanServe)
		}
		if i >= 0 {
			info := group[i]
			byChannel[channel] = append(byChannel[channel], info.GetRef().GetField())
			view.GlobalStatsLoadInfo = append(view.GlobalStatsLoadInfo, info)
		} else {
			// Preserve registration across recovery without retaining unusable files.
			view.GlobalStatsLoadInfo = append(view.GlobalStatsLoadInfo, &viewpb.GlobalStatsInfo{
				Ref: ref, Format: group[0].GetFormat(), HasUnresolvedSegments: group[0].GetHasUnresolvedSegments(),
			})
		}
	}
	for _, shard := range view.GetShards() {
		shard.GlobalStats = byChannel[shard.GetVchannel()]
	}
}

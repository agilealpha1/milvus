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

package model

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/json"
)

func TestGlobalStatsFlatKeyValidation(t *testing.T) {
	key := GlobalStatsKey{CollectionID: 1, VChannel: "channel", FieldID: 100, GlobalID: 2}
	require.NoError(t, key.Validate())
	for _, mutate := range []func(*GlobalStatsKey){
		func(k *GlobalStatsKey) { k.CollectionID = 0 },
		func(k *GlobalStatsKey) { k.VChannel = "" },
		func(k *GlobalStatsKey) { k.FieldID = 0 },
		func(k *GlobalStatsKey) { k.GlobalID = 0 },
	} {
		invalid := key
		mutate(&invalid)
		require.Error(t, invalid.Validate())
	}
}

func TestGlobalStatsNestedMetadataRecovery(t *testing.T) {
	const keyJSON = `{"scope":{"collectionID":1,"vchannel":"channel"},"field":{"fieldID":100,"globalID":2}}`
	key := GlobalStatsKey{CollectionID: 1, VChannel: "channel", FieldID: 100, GlobalID: 2}
	var info GlobalStatsInfo
	require.NoError(t, json.Unmarshal([]byte(`{"key":`+keyJSON+`,"format":"map","version":3,"partitions":[{"partitionID":10,"main":3207222276,"diffs":[{"fileIDs":[1165086283],"type":1,"ownerID":9}]}]}`), &info))
	require.NoError(t, info.Validate())
	require.Equal(t, key, info.Key)
	require.NoError(t, ValidateGlobalStatsLoadInfo(info.IntoProto()))
	encoded, err := json.Marshal(info)
	require.NoError(t, err)
	require.NotContains(t, string(encoded), `"scope"`)
	require.NotContains(t, string(encoded), `"field"`)
	var roundtrip GlobalStatsInfo
	require.NoError(t, json.Unmarshal(encoded, &roundtrip))
	require.Equal(t, info, roundtrip)
}

func TestGlobalStatsDiffJSONKeepsOwnersAndOrder(t *testing.T) {
	const data = `[{"type":2,"ownerID":7,"fileIDs":[20],"dmlTs":9},{"type":1,"ownerID":7,"fileIDs":[10,11],"dmlTs":8}]`
	var diffs GlobalStatsDiffs
	require.NoError(t, json.Unmarshal([]byte(data), &diffs))
	require.Equal(t, []int64{10, 11}, diffs[GlobalStatsSegment][7].FileIDs)
	require.Equal(t, []int64{20}, diffs[GlobalStatsCompaction][7].FileIDs)
	encoded, err := json.Marshal(diffs)
	require.NoError(t, err)
	require.JSONEq(t, `[{"type":1,"ownerID":7,"fileIDs":[10,11],"dmlTs":8},{"type":2,"ownerID":7,"fileIDs":[20],"dmlTs":9}]`, string(encoded))
	require.Error(t, json.Unmarshal([]byte(`[{"type":1,"ownerID":7,"fileIDs":[10]},{"type":1,"ownerID":7,"fileIDs":[11]}]`), &diffs))
}

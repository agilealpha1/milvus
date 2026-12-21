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
	"github.com/milvus-io/milvus/internal/json"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Read the original nested metadata as well as the flat representation written now.
func (k *GlobalStatsKey) UnmarshalJSON(data []byte) error {
	type plain GlobalStatsKey
	var value struct {
		plain
		Scope *plain `json:"scope"`
		Field *plain `json:"field"`
	}
	if err := json.Unmarshal(data, &value); err != nil {
		return err
	}
	if value.Scope != nil {
		if value.CollectionID != 0 || value.VChannel != "" {
			return merr.WrapErrDataIntegrityMsg("global stats key mixes flat and nested scope")
		}
		value.CollectionID, value.VChannel = value.Scope.CollectionID, value.Scope.VChannel
	}
	if value.Field != nil {
		if value.FieldID != 0 || value.GlobalID != 0 {
			return merr.WrapErrDataIntegrityMsg("global stats key mixes flat and nested field")
		}
		value.FieldID, value.GlobalID = value.Field.FieldID, value.Field.GlobalID
	}
	*k = GlobalStatsKey(value.plain)
	return nil
}

// Metadata JSON retains its array shape. Projections order owners the same way after recovery.
type globalStatsOwnedDiff struct {
	GlobalStatsDiff
	Type    GlobalStatsUpdateKind `json:"type"`
	OwnerID int64                 `json:"ownerID"`
}

func (d GlobalStatsDiffs) MarshalJSON() ([]byte, error) {
	var list []globalStatsOwnedDiff
	for kind, id := range d.sortedOwners() {
		list = append(list, globalStatsOwnedDiff{GlobalStatsDiff: d[kind][id], Type: kind, OwnerID: id})
	}
	return json.Marshal(list)
}

func (d *GlobalStatsDiffs) UnmarshalJSON(data []byte) error {
	var list []globalStatsOwnedDiff
	if err := json.Unmarshal(data, &list); err != nil {
		return err
	}
	var result GlobalStatsDiffs
	for _, diff := range list {
		if _, exists := result[diff.Type][diff.OwnerID]; exists {
			return merr.WrapErrDataIntegrityMsg("duplicate global stats diff owner")
		}
		result.Add(diff.Type, diff.OwnerID, diff.GlobalStatsDiff)
	}
	*d = result
	return nil
}

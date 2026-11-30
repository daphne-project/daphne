/*
 * Copyright 2025 The DAPHNE Consortium
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/Column.h>
#include <runtime/local/datastructures/DataObjectFactory.h>
#include <runtime/local/datastructures/HashSet.h>

#include <absl/container/flat_hash_set.h>

#include <cstddef>

// ****************************************************************************
// Struct for partial template specialization
// ****************************************************************************

template <typename DTRes, typename DTArg> struct ColBuildSemi {
    static void apply(DTRes *&res, const DTArg *rhsData, DCTX(ctx)) = delete;
};

// ****************************************************************************
// Convenience function
// ****************************************************************************

template <typename DTRes, typename DTArg> void colBuildSemi(DTRes *&res, const DTArg *rhsData, DCTX(ctx)) {
    ColBuildSemi<DTRes, DTArg>::apply(res, rhsData, ctx);
}

// ****************************************************************************
// (Partial) template specializations for different data/value types
// ****************************************************************************

// ----------------------------------------------------------------------------
// HashSet <- Column
// ----------------------------------------------------------------------------

// TODO: kernel ext -  https://daphne-project.github.io/daphne/Extensions/
template <typename VTData, typename HashFn> struct ColBuildSemi<HashSet<VTData, HashFn>, Column<VTData>> {
    static void apply(HashSet<VTData, HashFn> *&resHashSet, const Column<VTData> *rhsData, DCTX(_)) {
        const size_t numRhsData = rhsData->getNumRows();

        if (resHashSet == nullptr)
            resHashSet = DataObjectFactory::create<HashSet<VTData, HashFn>>(numRhsData);

        // Build phase.
        const VTData *valuesRhsData = rhsData->getValues();
        for (size_t r = 0; r < numRhsData; r++)
            resHashSet->insert(valuesRhsData[r]);
    }
};

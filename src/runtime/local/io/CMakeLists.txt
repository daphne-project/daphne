# Copyright 2021 The DAPHNE Consortium
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

add_library(IO
        FileIOCatalog.cpp
        utils.cpp
)
target_link_libraries(IO)

# Copy the IO extensions catalog file to the lib directory such that DAPHNE can find it there at start-up
# (even in binary releases).
SET(IOEXT_CATALOG_SRC_PATH ${PROJECT_SOURCE_DIR}/src/runtime/local/io/IOExtensions.json)
SET(IOEXT_CATALOG_LIB_PATH ${PROJECT_SOURCE_DIR}/lib/IOExtensions.json)
add_custom_command(
    OUTPUT ${IOEXT_CATALOG_LIB_PATH}
    COMMAND ${CMAKE_COMMAND} -E copy ${IOEXT_CATALOG_SRC_PATH} ${IOEXT_CATALOG_LIB_PATH}
    DEPENDS ${IOEXT_CATALOG_SRC_PATH} # only copy if the input file has changed
    COMMENT "Copying file IO extensions catalog from ${IOEXT_CATALOG_SRC_PATH} to ${IOEXT_CATALOG_LIB_PATH}"
)
add_custom_target(CopyIOExtCatalog DEPENDS ${IOEXT_CATALOG_LIB_PATH})

add_library(IOExtensions SHARED IOExtensions.cpp)
set_target_properties(IOExtensions PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/lib)
target_link_libraries(IOExtensions PUBLIC
        DataStructures
        LLVMSupport
        Util
        DaphneMetaDataParser
        Arrow::arrow_shared
        Parquet::parquet_shared
)
add_dependencies(IOExtensions CopyIOExtCatalog) # ensure up-to-date IO extensions catalog in lib directory
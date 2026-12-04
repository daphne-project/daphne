/*
 * Copyright 2026 The DAPHNE Consortium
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

class FileIOCatalog;

#include <string>

/**
 * @brief A parser for file IO extension information.
 */
class FileIOCatalogParser {
  public:
    FileIOCatalogParser() = default;

    /**
     * @brief Parses the given JSON file and registers each IO extension contained in it with the given `FileIOCatalog`.
     *
     * @param filePath The path to the IO extension catalog JSON file.
     * @param catalog The `FileIOCatalog` to register the discovered IO extensions with.
     * @param priority The priority to register the discovered IO extensions with.
     */
    void parseFileIOCatalog(const std::string &filePath, FileIOCatalog &catalog, int64_t priority) const;
};
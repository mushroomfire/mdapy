# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

# The commit the sources of a build come from, MDAPY_COMMIT, which the DFT
# writes into the record of each label: the hash of HEAD, with "-dirty" when
# tracked files differ from it, or "unknown" outside a git checkout (a build
# from the sdist). Configuring again, as every pip install does, reads it anew.
set(MDAPY_COMMIT "unknown")
find_package(Git QUIET)
if(GIT_FOUND)
  execute_process(
    COMMAND ${GIT_EXECUTABLE} rev-parse HEAD
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE mdapy_hash
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE mdapy_git_result
    ERROR_QUIET)
  if(mdapy_git_result EQUAL 0 AND mdapy_hash MATCHES "^[0-9a-f]+$")
    set(MDAPY_COMMIT ${mdapy_hash})
    execute_process(
      COMMAND ${GIT_EXECUTABLE} status --porcelain --untracked-files=no
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      OUTPUT_VARIABLE mdapy_changes
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET)
    if(NOT mdapy_changes STREQUAL "")
      string(APPEND MDAPY_COMMIT "-dirty")
    endif()
  endif()
endif()
message(STATUS "MDAPY commit: ${MDAPY_COMMIT}")

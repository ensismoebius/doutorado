set(THESIS_LIB_SOURCES
    lib/src/ThesisConfig.cpp
    lib/src/ThesisDataset.cpp
    lib/src/ThesisFeatureExtraction.cpp
    lib/src/ThesisHandcraftedFeatures.cpp
    lib/src/ThesisParaconsistent.cpp
    lib/src/ThesisClassifiers.cpp
    lib/src/ThesisOutput.cpp
    lib/src/ThesisPca.cpp
    lib/src/EegPairing.cpp
    lib/src/VoiceDegradation.cpp
    lib/src/VoiceDysphonia.cpp
    lib/src/DegradeVoices.cpp
    lib/src/DegradedVoiceCache.cpp
    lib/src/ParaconsistentSubsets.cpp
    lib/src/ThesisPerFold.cpp
    lib/src/FeatureDiskCache.cpp
    lib/src/FoldCheckpoint.cpp
)

# ── generated ThesisParameters.hpp from thesis_parameters.toml ──────────────
# Uses $HOME/.venv/bin/python ONLY (no fallback) so tomllib is guaranteed.
set(THESIS_PARAMETERS_TOML "${CMAKE_CURRENT_SOURCE_DIR}/thesis_parameters.toml")
set(THESIS_PARAMETERS_GEN "${CMAKE_SOURCE_DIR}/scripts/lib/generate_thesis_parameters_hpp.py")
set(THESIS_PARAMETERS_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(THESIS_PARAMETERS_HPP "${THESIS_PARAMETERS_GEN_DIR}/ThesisParameters.hpp")
set(THESIS_PARAMETERS_PYTHON "$ENV{HOME}/.venv/bin/python")
if(NOT EXISTS "${THESIS_PARAMETERS_PYTHON}")
    message(FATAL_ERROR
        "ThesisParameters.hpp generator requires $HOME/.venv/bin/python "
        "(not found: ${THESIS_PARAMETERS_PYTHON}). No fallback is allowed.")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${THESIS_PARAMETERS_TOML}"
    "${THESIS_PARAMETERS_GEN}")
execute_process(
    COMMAND "${THESIS_PARAMETERS_PYTHON}" "${THESIS_PARAMETERS_GEN}"
        --toml "${THESIS_PARAMETERS_TOML}"
        --out "${THESIS_PARAMETERS_HPP}"
        --check-used-in "${CMAKE_CURRENT_SOURCE_DIR}"
    RESULT_VARIABLE THESIS_PARAMS_RC
    ERROR_VARIABLE THESIS_PARAMS_ERR
)
if(NOT THESIS_PARAMS_RC EQUAL 0)
    message(FATAL_ERROR "Failed to generate ThesisParameters.hpp:\n${THESIS_PARAMS_ERR}")
endif()

add_library(thesis_lib STATIC ${THESIS_LIB_SOURCES})

target_include_directories(thesis_lib
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/include
        ${THESIS_PARAMETERS_GEN_DIR}
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(thesis_lib
    PUBLIC
        tensor
        layers
        data_loaders
        dataLoaders_10_1117
        dataLoaders_10_1117_windowing
        wavelet
        waveCoreLib
        paraconsistent
        statistics
        util
        optimizers
        serialization
        nn_progress
        lstm_models
        autoencoder_models      # ProtocolAutoencoder (ANN-AE) + ProtocolSpikingAutoencoder (SNN-AE)
        meeting01_lib           # Meeting01Energy: the inference-energy ledger (Lemaire 2022)
        nlohmann_json_wrapper
        matioCpp
        cnpy-static
        world_vendor    # VoiceDysphonia.cpp: WORLD vocoder (cmake/VendorWorld.cmake)
        xtensor xtensor-blas
        Eigen3::Eigen   # ThesisPca.cpp
        SQLite3::SQLite3   # ThesisDataset.cpp: trial metadata for the EEG pairing
)

configure_xtensor_parallel_target(thesis_lib)

# ── executable ──────────────────────────────────────────────────────────────

add_executable(thesis
    ${CMAKE_CURRENT_SOURCE_DIR}/thesis.cpp
)

target_include_directories(thesis
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(thesis
    PRIVATE
        thesis_lib
        OpenMP::OpenMP_CXX
        xtensor xtensor-blas
        matioCpp
        cnpy-static
        z
)

configure_xtensor_parallel_target(thesis)

# The feature vectors a profile computes, clean and degraded, one row per sample
# (tools/thesis_features.cpp; read by scripts/pipeline/thesis/07_thesis_identity_margin.py).
add_executable(thesis_features
    ${CMAKE_CURRENT_SOURCE_DIR}/tools/thesis_features.cpp
)
target_include_directories(thesis_features
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(thesis_features
    PRIVATE
        thesis_lib
        OpenMP::OpenMP_CXX
        xtensor xtensor-blas
        matioCpp
        cnpy-static
        z
)
configure_xtensor_parallel_target(thesis_features)

# Dump exact outer fold train/enrol/probe indices via outer_fold_rows() for 19_thesis_ubm_reference.py.
add_executable(thesis_dump_folds
    ${CMAKE_CURRENT_SOURCE_DIR}/tools/thesis_dump_folds.cpp
)
target_include_directories(thesis_dump_folds
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(thesis_dump_folds
    PRIVATE
        thesis_lib
        nlohmann_json_wrapper
        OpenMP::OpenMP_CXX
        xtensor xtensor-blas
        matioCpp
        cnpy-static
        z
)
configure_xtensor_parallel_target(thesis_dump_folds)

# How long one authentication takes, stage by stage (tools/thesis_response_time.cpp): the device
# limit of 2 s on a Raspberry Pi 3. Built for the device by scripts/pipeline/thesis/15_thesis_response_time.py.
add_executable(thesis_response_time
    ${CMAKE_CURRENT_SOURCE_DIR}/tools/thesis_response_time.cpp
)
target_include_directories(thesis_response_time
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(thesis_response_time
    PRIVATE
        thesis_lib
        OpenMP::OpenMP_CXX
        xtensor xtensor-blas
        matioCpp
        cnpy-static
        z
)
configure_xtensor_parallel_target(thesis_response_time)

# Standalone controlled ablation for TrainerConfig::snn_lr_scale (thesis sec:resAblacaoLrBiofisico).
add_executable(thesis_snn_lr_scale_ablation
    ${CMAKE_CURRENT_SOURCE_DIR}/tools/thesis_snn_lr_scale_ablation.cpp
)
target_include_directories(thesis_snn_lr_scale_ablation
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(thesis_snn_lr_scale_ablation
    PRIVATE
        thesis_lib
        OpenMP::OpenMP_CXX
        xtensor xtensor-blas
        matioCpp
        cnpy-static
        z
)
configure_xtensor_parallel_target(thesis_snn_lr_scale_ablation)

# ── copy profiles to build dir ───────────────────────────────────────────────

file(GLOB THESIS_PROFILE_JSON "${CMAKE_CURRENT_SOURCE_DIR}/profiles/*.json")
if(THESIS_PROFILE_JSON)
    add_custom_command(TARGET thesis POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:thesis>/profiles
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${THESIS_PROFILE_JSON}
            $<TARGET_FILE_DIR:thesis>/profiles
        VERBATIM
    )
endif()

# ── smoke-test profile mirroring ─────────────────────────────────────────────
# Regenerate profiles/smoke/ whenever any source profile (or the generator)
# changes. thesis_make_smoke_profiles.py is stdlib-only (no torch/numpy), so any
# python3 works. CONFIGURE_DEPENDS re-globs when profiles are added/removed.
# Only the source phase directories are globbed (never profiles/smoke/) so the
# generated mirror is not an input to its own generation.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(NOT Python3_EXECUTABLE)
    find_program(Python3_EXECUTABLE NAMES python3 python)
endif()

if(Python3_EXECUTABLE)
    file(GLOB_RECURSE THESIS_SOURCE_PROFILES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/profiles/phase00/*.json"
        "${CMAKE_CURRENT_SOURCE_DIR}/profiles/phase01/*.json")
    # profiles/debug.json is a gitignored, user-local profile: only use it when
    # present so a fresh checkout still configures/builds cleanly.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/profiles/debug.json")
        list(APPEND THESIS_SOURCE_PROFILES "${CMAKE_CURRENT_SOURCE_DIR}/profiles/debug.json")
    endif()

    set(THESIS_SMOKE_GEN "${CMAKE_SOURCE_DIR}/scripts/testing/thesis_make_smoke_profiles.py")
    set(THESIS_SMOKE_STAMP "${CMAKE_CURRENT_BINARY_DIR}/thesis_smoke_profiles.stamp")

    add_custom_command(
        OUTPUT ${THESIS_SMOKE_STAMP}
        COMMAND ${Python3_EXECUTABLE} ${THESIS_SMOKE_GEN}
        COMMAND ${CMAKE_COMMAND} -E touch ${THESIS_SMOKE_STAMP}
        DEPENDS ${THESIS_SOURCE_PROFILES} ${THESIS_SMOKE_GEN}
        COMMENT "Mirroring Thesis smoke profiles (profiles/smoke/)"
        VERBATIM)

    add_custom_target(thesis_smoke_profiles ALL DEPENDS ${THESIS_SMOKE_STAMP})
else()
    message(WARNING "python3 not found — Thesis smoke profiles will not auto-regenerate")
endif()

# ── phase00 paraconsistent ranking tables (thesis) ───────────────────────────
# Rebuilds the ranked LaTeX longtables in the thesis whenever any phase00
# result JSON changes. NOT part of ALL: results/phase00/*_summary.json only
# exist after an actual phase00 run (scripts/testing/run_thesis_profiles.sh
# phase00), so this must be invoked explicitly:
#   cmake --build <preset-dir> --target e05_phase00_paraconsistent_tables
if(Python3_EXECUTABLE)
    file(GLOB THESIS_PHASE00_RESULTS CONFIGURE_DEPENDS
        "${CMAKE_SOURCE_DIR}/results/phase00/*_summary.json")

    set(THESIS_PHASE00_TABLES_GEN "${CMAKE_SOURCE_DIR}/scripts/pipeline/thesis/thesis_build_phase00_paraconsistent_tables.py")
    set(THESIS_PHASE00_RESULTS_DIR "${CMAKE_SOURCE_DIR}/results/phase00")
    set(THESIS_PHASE00_TABLES_DIR "${CMAKE_SOURCE_DIR}/../../documentation/00-thesis/monography/tables")
    set(THESIS_PHASE00_TABLES_STAMP "${CMAKE_CURRENT_BINARY_DIR}/e05_phase00_paraconsistent_tables.stamp")

    add_custom_command(
        OUTPUT ${THESIS_PHASE00_TABLES_STAMP}
        COMMAND ${Python3_EXECUTABLE} ${THESIS_PHASE00_TABLES_GEN}
            --results-dir ${THESIS_PHASE00_RESULTS_DIR}
            --tables-dir ${THESIS_PHASE00_TABLES_DIR}
        COMMAND ${CMAKE_COMMAND} -E touch ${THESIS_PHASE00_TABLES_STAMP}
        DEPENDS ${THESIS_PHASE00_RESULTS} ${THESIS_PHASE00_TABLES_GEN}
        COMMENT "Ranking Experiment05 phase00 results by d_truth (thesis LaTeX tables)"
        VERBATIM)

    add_custom_target(e05_phase00_paraconsistent_tables DEPENDS ${THESIS_PHASE00_TABLES_STAMP})
endif()

add_subdirectory(tests)

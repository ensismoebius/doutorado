add_executable(thesis_profile_audit_gtest
    thesis_profile_audit_gtest.cpp
)

target_include_directories(thesis_profile_audit_gtest
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_link_libraries(thesis_profile_audit_gtest
    PRIVATE
        google_test
        thesis_lib
        xtensor xtensor-blas
        cnpy-static
)

include(GoogleTest)
# One ctest entry, not gtest_discover_tests: the binary has 22 000 cases (8 checks on each of the
# 2 754 profiles). Registering them one by one took CMake more than 8 minutes per link, and ctest
# would start one process per case. The binary runs every case and names the ones that fail.
add_test(NAME thesis_profile_audit_gtest COMMAND thesis_profile_audit_gtest)
configure_xtensor_parallel_target(thesis_profile_audit_gtest)

# ── Feature extraction unit tests ────────────────────────────────────────────
add_executable(thesis_feature_extraction_gtest
    thesis_feature_extraction_gtest.cpp
    thesis_strict_config_gtest.cpp
    thesis_biomex_dataset_gtest.cpp
    thesis_pca_gtest.cpp
    thesis_spectrum_parity_gtest.cpp
    thesis_cli_gtest.cpp
)

target_include_directories(thesis_feature_extraction_gtest
    PRIVATE
        ${cnpy_SOURCE_DIR}   # thesis_spectrum_parity_gtest: the scipy/torch fixture
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_link_libraries(thesis_feature_extraction_gtest
    PRIVATE
        google_test
        thesis_lib
        xtensor xtensor-blas
        cnpy-static
)

gtest_discover_tests(thesis_feature_extraction_gtest)
configure_xtensor_parallel_target(thesis_feature_extraction_gtest)

# ── Classifier unit tests ────────────────────────────────────────────────────
add_executable(thesis_classifiers_gtest
    thesis_classifiers_gtest.cpp
    thesis_protocol_gtest.cpp
    thesis_per_fold_gtest.cpp
    thesis_dsnn_eval_mode_gtest.cpp
    thesis_seed_rule_gtest.cpp
    thesis_skip_gtest.cpp
)

target_include_directories(thesis_classifiers_gtest
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_link_libraries(thesis_classifiers_gtest
    PRIVATE
        google_test
        thesis_lib
        xtensor xtensor-blas
        cnpy-static
        OpenMP::OpenMP_CXX
)

gtest_discover_tests(thesis_classifiers_gtest)
configure_xtensor_parallel_target(thesis_classifiers_gtest)

# ── Output-artifact contract tests ──────────────────────────────────────────
add_executable(thesis_output_gtest
    thesis_output_gtest.cpp
)

target_include_directories(thesis_output_gtest
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_link_libraries(thesis_output_gtest
    PRIVATE
        google_test
        thesis_lib
        xtensor xtensor-blas
        cnpy-static
        OpenMP::OpenMP_CXX
)

gtest_discover_tests(thesis_output_gtest)
configure_xtensor_parallel_target(thesis_output_gtest)

# ── Spike-loss end-to-end smoke (SpikeCount / SpikeTime actually train) ──────
add_executable(thesis_spike_loss_e2e_gtest
    thesis_spike_loss_e2e_gtest.cpp
)

target_include_directories(thesis_spike_loss_e2e_gtest
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_link_libraries(thesis_spike_loss_e2e_gtest
    PRIVATE
        google_test
        thesis_lib
        xtensor xtensor-blas
        cnpy-static
        OpenMP::OpenMP_CXX
)

gtest_discover_tests(thesis_spike_loss_e2e_gtest)
configure_xtensor_parallel_target(thesis_spike_loss_e2e_gtest)

add_executable(thesis_freearch_gtest freearch_gtest.cpp)
target_include_directories(thesis_freearch_gtest PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(thesis_freearch_gtest PRIVATE google_test thesis_lib xtensor xtensor-blas cnpy-static OpenMP::OpenMP_CXX)
gtest_discover_tests(thesis_freearch_gtest)
configure_xtensor_parallel_target(thesis_freearch_gtest)

# ── Simulated dysphonia (WORLD) ──────────────────────────────────────────────
add_executable(thesis_voice_dysphonia_gtest
    thesis_voice_dysphonia_gtest.cpp
)

target_include_directories(thesis_voice_dysphonia_gtest
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_link_libraries(thesis_voice_dysphonia_gtest
    PRIVATE
        google_test
        thesis_lib
        OpenMP::OpenMP_CXX   # the thread-independence test runs the calls in an OpenMP loop
        xtensor xtensor-blas
        cnpy-static
)

gtest_discover_tests(thesis_voice_dysphonia_gtest)
configure_xtensor_parallel_target(thesis_voice_dysphonia_gtest)

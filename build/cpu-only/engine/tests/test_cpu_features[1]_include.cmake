if(EXISTS "/home/sunil/Doli.cpp/build/cpu-only/tests/test_cpu_features")
  if(NOT EXISTS "/home/sunil/Doli.cpp/build/cpu-only/engine/tests/test_cpu_features[1]_tests.cmake" OR
     NOT "/home/sunil/Doli.cpp/build/cpu-only/engine/tests/test_cpu_features[1]_tests.cmake" IS_NEWER_THAN "/home/sunil/Doli.cpp/build/cpu-only/tests/test_cpu_features" OR
     NOT "/home/sunil/Doli.cpp/build/cpu-only/engine/tests/test_cpu_features[1]_tests.cmake" IS_NEWER_THAN "${CMAKE_CURRENT_LIST_FILE}")
    include("/usr/share/cmake-3.28/Modules/GoogleTestAddTests.cmake")
    gtest_discover_tests_impl(
      TEST_EXECUTABLE [==[/home/sunil/Doli.cpp/build/cpu-only/tests/test_cpu_features]==]
      TEST_EXECUTOR [==[]==]
      TEST_WORKING_DIR [==[/home/sunil/Doli.cpp/build/cpu-only/engine/tests]==]
      TEST_EXTRA_ARGS [==[]==]
      TEST_PROPERTIES [==[LABELS;unit]==]
      TEST_PREFIX [==[]==]
      TEST_SUFFIX [==[]==]
      TEST_FILTER [==[]==]
      NO_PRETTY_TYPES [==[FALSE]==]
      NO_PRETTY_VALUES [==[FALSE]==]
      TEST_LIST [==[test_cpu_features_TESTS]==]
      CTEST_FILE [==[/home/sunil/Doli.cpp/build/cpu-only/engine/tests/test_cpu_features[1]_tests.cmake]==]
      TEST_DISCOVERY_TIMEOUT [==[5]==]
      TEST_XML_OUTPUT_DIR [==[]==]
    )
  endif()
  include("/home/sunil/Doli.cpp/build/cpu-only/engine/tests/test_cpu_features[1]_tests.cmake")
else()
  add_test(test_cpu_features_NOT_BUILT test_cpu_features_NOT_BUILT)
endif()

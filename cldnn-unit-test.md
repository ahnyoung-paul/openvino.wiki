# clDNN unit test



## Structure of unit test

clDNN unit test is the intel gpu plugin level unit test based google gtest.

This is the structure of cldnn unit tests.

```bash
openvino/src/plugins/intel_gpu/tests	- root of cldnn unit test
|── fusions
|── module_tests 				
|── test_cases
└── test_utils
```

- fusions
  - fusing related unit-tests. all primitives related fusing should have fusing unit tests.
  - fusion_test_common.cpp is base code to define BaseFusingTest
- module_tests 
  - Unit tests for plugin level functionality such as cldnn::program, format and layout
- test_cases
  - Unit tests for each primitives such as convolution
  - Unit tests to check functionality of specific functions such as cache and border
- test_utils
  - Base functions of unit test such as get_test_engine() which returns cldnn::engine
  - Utility functions such as Float16, random_gen and uniform_quantized_real_distribution



## How to build

1. Turn on ENABLE_TESTS and ENABLE_CLDNN_TESTS in cmake option

   ```bash
   cmake -DCMAKE_BUILD_TYPE=Release \
       -DENABLE_TESTS=ON \
       -DENABLE_CLDNN_TESTS=ON \
       -DENABLE_CLDNN=ON ..
   ```

2. Build

   ```bash
   make clDNN_unit_tests
   ```



## How to run

You can run clDNN_unit_tests64 in bin folder. if you want to run specific unit test, you can use gtest_filter option as follows:

```
./clDNN_unit_tests64 --gtest_filter='*filter_name*'
```

then, you can get the result like this

```bash
openvino/bin/intel64/Release$ export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$PWD
openvino/bin/intel64/Release$ ./clDNN_unit_tests64 --gtest_filter='*fusings_gpu/conv_fp32_reorder_fsv16_to_bfyx.basic/0*'
Running main() from /home/openvino/thirdparty/gtest/gtest/googletest/src/gtest_main.cc
Note: Google Test filter = *fusings_gpu/conv_fp32_reorder_fsv16_to_bfyx.basic/0*
[==========] Running 1 test from 1 test suite.
[----------] Global test environment set-up.
[----------] 1 test from fusings_gpu/conv_fp32_reorder_fsv16_to_bfyx
[ RUN      ] fusings_gpu/conv_fp32_reorder_fsv16_to_bfyx.basic/0
[       OK ] fusings_gpu/conv_fp32_reorder_fsv16_to_bfyx.basic/0 (84 ms)
[----------] 1 test from fusings_gpu/conv_fp32_reorder_fsv16_to_bfyx (84 ms total)
[----------] Global test environment tear-down
[==========] 1 test from 1 test suite ran. (85 ms total)
[  PASSED  ] 1 test.
```



## GTest macros used in clDNN unit test

clDNN unit tests used 2 types gtest macros: **TEST** and **TEST_P**

- **TEST**

  ```c++
  TEST(user_event, can_create_as_not_complete_and_set) {
      auto& stream = get_test_stream();
      auto user_ev = stream.create_user_event(false);
      user_ev->set();
  
      ASSERT_NE(std::dynamic_pointer_cast<ocl::ocl_user_event>(user_ev), nullptr);
  }
  ```

  - TEST is the simple test case macro.

  - To make test-case using TEST,  define an individual test named *`TestName`* in the test suite *`TestSuiteName`*

    ```
    TEST(TestSuiteName, TestName) {
      ... test body ...
    }
    ```

  - The test body can be any code under test. To determine the outcomes within the test body, user assertion such as *EXPECT_EQ* and *ASSERT_NE*.

    

- **TEST_P**

  ```c++
  #define CASE_SPACE_TO_DEPTH_F32_1 { 2, 2, 8, 10 }, { 2, 8, 4, 5 }, space_to_depth::depth_mode::blocks_first, data_types::f32, format::bfyx, 2, data_types::f32, format::bfyx
  #define CASE_SPACE_TO_DEPTH_F32_2 { 1, 2, 6, 6, 6 },  { 1, 54, 2, 2, 2 }, space_to_depth::depth_mode::depth_first, data_types::f32, format::bfzyx, 3, data_types::f32, format::bfyx
  
  class space_to_depth_quantize_i8 : public SpaceToDepthFusingsTest {};
  TEST_P(space_to_depth_quantize_i8, basic) {
      auto p = GetParam();
      create_topologies(
          input_layout("input", get_input_layout(p)),
          data("out_low", get_mem(get_single_element_layout(p), -128)),
          ...
          reorder("reorder_bfyx", "quant", format::bfyx, data_types::f32)
      );
  
      tolerance = 1.f;
      execute(p);
  }
  
  INSTANTIATE_TEST_SUITE_P(fusings_gpu, space_to_depth_quantize_i8, ::testing::ValuesIn(std::vector<space_to_depth_params>{
      space_to_depth_params{ CASE_SPACE_TO_DEPTH_F32_1, 2, 3 },
      space_to_depth_params{ CASE_SPACE_TO_DEPTH_F32_2, 2, 3 },
  }));
  ```

  - TEST_P is used to set test case using test parameter sets.

  - To make test-case using TEST_P, define an individual value-parameterized test named *`TestName`* that uses the test fixture class *`TestFixtureName`* which is the test suit name.

    ```
    TEST_P(TestFixtureName, TestName) {
      ... statements ...
    }
    ```

  - Then, instantiates the value-parameterized test suite *`TestSuiteName`* which is defined defined with TEST_P

    ```c++
    INSTANTIATE_TEST_SUITE_P(InstantiationName,TestSuiteName,param_generator)
    ```



## How to debug
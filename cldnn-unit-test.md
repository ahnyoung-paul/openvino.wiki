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
  - Unit tests for plugin level functionality such as program, format and layout
- test_cases
  - Unit tests for each primitives such as convolution
  - Unit tests to check functionality of specific functions such as cache and border
- test_utils
  - Base functions of unit test such as get_test_engine() which returns cldnn::engine
  - Utility functions such as Float16, random_gen and uniform_quantized_real_distribution



## How to build

1. Turn on ENABLE_TESTS and ENABLE_CLDNN_TESTS in cmake option

   ```
   cmake -DCMAKE_BUILD_TYPE=Release \
       -DENABLE_TESTS=ON \
       -DENABLE_CLDNN_TESTS=ON \
       -DENABLE_CLDNN=ON ..
   ```

2. Build

   ```
   make clDNN_unit_tests
   ```



## How to run

You can run clDNN_unit_tests64 in bin folder. if you want to run specific unit test, you can use gtest_filter option as follows:

```
./clDNN_unit_tests64 --gtest_filter='*filter_name*'
```

then, you can get the result like this

```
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



## How to create test cases

## How to debug

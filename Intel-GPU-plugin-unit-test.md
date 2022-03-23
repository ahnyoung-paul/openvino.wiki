# Intel GPU unit test

`[Mingyu] I think we need to start by answering "why clDNN unit tests are required on top of functional test? e.g. for kernel-specific testing, testing with fusion disabled...", "What is expected coverage of cldnn unit tests?"`

`[Done][Mingyu] Let's use the term intel_gpu instead of cldnn if we don't have to use the word "cldnn".`


## Structure of unit test

Intel GPU unit test (a.k.a clDNN unit test) is a set of unit tests each of which is for testing the functional behavior of GPU plugin's primitive and interface. 

There are 4 sub categories of unit tests as below.

```bash
openvino/src/plugins/intel_gpu/tests	- root of Intel GPU unit test
|── fusions
|── module_tests 				
|── test_cases
└── test_utils
```

- fusions
  - Unit tests related the fusions of each primitive. <!--[Taylor] Tests to check whether the fusion is done as expected.  -->
  - fusion_test_common.cpp has base class to define BaseFusingTest which compares the result between fused and not fused networks.
            <!--[Taylor] Please describe some details for the infra itself. For example, 
             * fusion_test_common.cpp: The base class for fusing test, i.e., BaseFusingTest [link to the code], is described here. It tests whether the fusing is successful or not by comparing the execution results of the two networks created from the target topology to check. Here it checks not only the output values but also the # of total primitives too. Note that the # of total primitives are to be specified by the creator of the test, according to the expected fusing results. For example...   
             * [primtive_name]_fusion_tests.cpp: The test instance for each primitive [primitive_name]. The detail of how to add each instance is described below. [section link] -->

- module_tests 
  - Unit tests for high level interface of Intel GPU plugin such as cldnn::program, format and layout

`[Mingyu] Could you check with Russia team on the difference between module tests and test_cases? layout test is not high level interface test..`

- test_cases
  - Unit tests for all primitives such as convolution and activation
  - Unit tests for configurations to set cl_cache, cl_mem allocation and cl_commad_queue mode

`[Mingyu] What do you mean by cache? is it clcache? => yes`

`[Done][Mingyu] Why do you mean by border? is it a primitive? Then you don't need to mention it here.`

- test_utils
  - Defined base functions of unit test such as get_test_engine() which returns cldnn::engine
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

3. You can find clDNN_unit_tests64 in bin directory after build


## How to run unit test

You can run clDNN_unit_tests64 in bin directory which is the output of openvino build.

If you want to run specific unit test, you can use gtest_filter option as follows:

```
./clDNN_unit_tests64 --gtest_filter='*filter_name*'
```

Then, you can get the result like this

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



### gtest macros used in Intel GPU unit test

Intel GPU unit tests is based on GoogleTest (aka gtest)

This test is used 2 types of test macros(**TEST** and **TEST_P**) from gtest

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

You can find more detail from https://google.github.io/googletest/reference/testing.html



### How to compare outcomes of each unit test

- **test_cases, module_tests**

  - Create test cases using TEST.

  - Compare outcomes with expected data using Assertion.

`[Mingyu] Could you share BKM to prepare the test vector?`

    ```c++
    TEST(batch_to_space_fp16_gpu, i4321_bs1212_cb0010_ce0101) {
        //  Input  :      4x3x2x1
        //  Block shape : 1x2x1x2
        //  Crops begin : 0x0x1x0
        //  Crops end :   0x1x0x1
        //  Output :      1x5x1x1
        //  Input values in fp16
    
        auto& engine = get_test_engine();
        tensor input_shape = tensor{batch(4), feature(3), spatial(1, 2)};
        auto input = engine.allocate_memory({ data_types::f16, format::bfyx, input_shape });
    
        set_values(input, {
            FLOAT16(0.0f), FLOAT16(1.0f), FLOAT16(2.0f), FLOAT16(3.0f),
            FLOAT16(4.0f), FLOAT16(5.0f), FLOAT16(6.0f), FLOAT16(7.0f),
            FLOAT16(8.0f), FLOAT16(9.0f), FLOAT16(10.0f), FLOAT16(11.0f),
            FLOAT16(12.0f), FLOAT16(13.0f), FLOAT16(14.0f), FLOAT16(15.0f),
            FLOAT16(16.0f), FLOAT16(17.0f), FLOAT16(18.0f), FLOAT16(19.0f),
            FLOAT16(20.0f), FLOAT16(21.0f), FLOAT16(22.0f), FLOAT16(23.0f)
        });
    
        topology topology;
        topology.add(input_layout("Input", input->get_layout()));
        topology.add(batch_to_space("batch_to_space", "Input", tensor(format::bfyx, {1,2,1,2}, 1),
                                                               tensor(format::bfyx, {0,0,1,0}, 0),
                                                               tensor(format::bfyx, {0,1,0,1}, 0),
                                                               tensor(format::bfyx, {1,5,1,1}, 1)));
        network network(engine, topology);
    
        network.set_input_data("Input", input);
    
        auto outputs = network.execute();
    
        auto output = outputs.at("batch_to_space").get_memory();
        cldnn::mem_lock<uint16_t> output_ptr(output, get_test_stream());
    
        std::vector<float> expected_results = {
            1.f, 13.f, 3.f, 15.f, 5.f
        };
    
        ASSERT_EQ(output_ptr.size(), expected_results.size());
    
        for (size_t i = 0; i < expected_results.size(); ++i) {
            EXPECT_EQ(expected_results[i], float16_to_float32(output_ptr[i]));
        }
    }
    ```

    

- **fusions**

  - Create test cases using TEST_P.

  - All TestFixtureName of fusing test case inheritances BaseFusingTest which has *execute* method as follow:

    ```c++
    class BatchToSpaceFusingsTest : public ::BaseFusingTest<batch_to_space_test_params> {
    public:
        void execute(batch_to_space_test_params& p) {
            auto input_prim = get_mem(get_input_layout(p));
    
            network network_not_fused(this->engine, this->topology_non_fused, bo_not_fused);
            network network_fused(this->engine, this->topology_fused, bo_fused);
    
            network_fused.set_input_data("input", input_prim);
            network_not_fused.set_input_data("input", input_prim);
    
            compare(network_not_fused, network_fused, p);
        }
    
        layout get_input_layout(batch_to_space_test_params& p) {
            return layout{ p.input_type, p.input_format, p.input_size };
        }
    
        layout get_per_channel_layout(batch_to_space_test_params& p) {
            return layout{ p.default_type, p.default_format, tensor{ 1, p.output_size.feature[0], 1, 1 } };
        }
    };
    ```

    

    - In *execute* method, test-case creates 2 networks(the one is fused network and the other is not fused network) and then call *compare* methods.

    - *compare* method executes each networks and compare output primitives between fused and not fused networks.

      
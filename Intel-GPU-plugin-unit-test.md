<!--
[Mingyu]
	• What is the difference between functional test and unit test?
	• module test can use TEST_P.
	• TEST and TEST_P are about "how to make test cases", not "how to run test cases"
	• Could you add brief description(1~2 lines) on "what is fusion?"
	• Isn't it necessary to mention checking optimized-graph after creating test?
	• Could you describe how we can get the test input/output of the test?
-->


# Intel GPU unit test

<!-- `[Mingyu] I think we need to start by answering "why clDNN unit tests are required on top of functional test? e.g. for kernel-specific testing, testing with fusion disabled...", "What is expected coverage of cldnn unit tests?"` `[Done][Mingyu] Let's use the term intel_gpu instead of cldnn if we don't have to use the word "cldnn".` --> 
## Structure of unit test

Intel GPU unit test (a.k.a clDNN unit test) is a set of unit tests each of which is for testing all primitives, fusions and fundamental core types of GPU plugin. 
There are 4 sub categories of unit tests as below.

```bash
openvino/src/plugins/intel_gpu/tests	- root of Intel GPU unit test
|── fusions
|── module_tests 				
|── test_cases
└── test_utils
```

- fusions
  - Unit tests to check whether the fusion is done as expected . <!--[Taylor] Tests to check whether the fusion is done as expected.  -->
  - fusion_test_common.cpp
     - The base class for fusing test, i.e., [BaseFusingTest](https://github.com/openvinotoolkit/openvino/blob/aded1a2c703fab75a93aaffbf5d7b0585a9d3ac4/src/plugins/intel_gpu/tests/fusions/fusion_test_common.hpp#L19), is implemented here. It tests whether the fusing is successful or not by comparing the execution results of the two networks, one is the fused network, the other is non fused network for same topology.
       - [BaseFusingTest](https://github.com/openvinotoolkit/openvino/blob/aded1a2c703fab75a93aaffbf5d7b0585a9d3ac4/src/plugins/intel_gpu/tests/fusions/fusion_test_common.hpp#L19) has an important method called *compare()*. the *compare()* method has the following three tasks
            - Execute two networks (fused network and not fused network)
            - Compare the actual  number of executed primitives with the expected number of executed primitives in test params
            - Compare the results between fused network and non fused network
  - eltwise_fusing_test.cpp
       - Check whether or not eltwise is fused to other primitives as expected
  - [primitive_name]_fusion_test.cpp
       - Check that nodes such as eltwise or activation are fusing to the [primitive_name] as expected
  - The detail of how to add each instance is described [below](https://github.com/ahnyoung-paul/openvino/wiki/Intel-GPU-plugin-unit-test#how-to-make-test-case).
       ​    <!-- [Done][Taylor] Please describe some details for the infra itself. For example, fusion_test_common.cpp: The base class for fusing test, i.e., BaseFusingTest [link to the code], is described here. It tests whether the fusing is successful or not by comparing the execution results of the two networks created from the target topology to check. Here it checks not only the output values but also the # of total primitives too. Note that the # of total primitives are to be specified by the creator of the test, according to the expected fusing results. For example...   
        [primtive_name]_fusion_tests.cpp: The test instance for each primitive [primitive_name]. The detail of how to add each instance is described below. [section link] -->
  
- test_cases
  - It is mainly checking that cldnn primitives and topology creation are working as designed
  - It also checks configurations for OpenCL functionalities such as cl_cache, cl_mem allocation and cl_command_queue modes
<!-- `[Done][Mingyu] What do you mean by cache? is it clcache? => yes` -->
<!-- `[Done][Mingyu] Why do you mean by border? is it a primitive? Then you don't need to mention it here.` Yes, border is prim -->

- module_tests 
  - Unit tests for fundamental core modules such as ocl_user_events, format, layout, and usm memory
    - Check ocl_user_event is working as expected
    - Check all format is converted to the string and trait
    - Check various layouts are created as expected
    - Check usm_host and  usm device memory buffer creation and read/write functionality

- test_utils
  - Defined base functions of unit test such as *get_test_engine()* which returns cldnn::engine
  - Utility functions such as Float16, random_gen and uniform_quantized_real_distribution
<!-- `[Mingyu] Could you check with Russia team on the difference between module tests and test_cases? layout test is not high level interface test..` -->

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

3. You can find _clDNN_unit_tests64_ in bin directory after build


## How to run unit test

You can run _clDNN_unit_tests64_ in bin directory which is the output of openvino build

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

Intel GPU unit tests is based on [GoogleTest (aka gtest)](https://google.github.io/googletest/)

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

  - The test body can be any code under test. To determine the outcomes within the test body, use assertion such as *EXPECT_EQ* and *ASSERT_NE*.

    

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

  - TEST_P is used to set test case using test parameter sets
  - To make test-case using TEST_P, define an individual value-parameterized test named *`TestName`* that uses the test fixture class *`TestFixtureName`* which is the test suite name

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

<!-- `[Mingyu] Could you share BKM to prepare the test vector?` Please check my updates -->

## How to make test case

#### module_test and test_cases

- This test cases is based on TEST and check the test result by comparing the execution results with expected values after running network created from the target topology to check.

- *Input/filter/stride/output* data

  - Make simple *input/Filter(Weight)/stride* for the according to the purpose of the each test and get the expected layout from *input/filter/stride*. 

  - layout order in *engine.allocation_memory* is not *bfyx* but *bfxy*. For example, if input is {1,1,4,5}, the layout should be followed

    ```C++
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 5, 4 } });
    ```

  - Then, Fill the test values using *set_values* function and add it to topology.

    ```C++
    set_values(input, {
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f,
        2.0f, 2.0f, 3.0f, 4.0f, 6.0f, 
        3.0f, 3.0f, 3.0f, 5.0f, 1.0f, 
        1.0f, 1.0f, 1.0f, 1.0f, 1.0f });
    
    topology topology(
        input_layout("input", input->get_layout()),
        data("weights", weights),
        convolution("conv", "input", { "weights" }, { 1, 1, 1, 2 })); // stride is { 1, 1, 1, 2 }
    ```

  - In the case of stride, add stride info to convolution as options like example

- This is the sample unit test case for general test

  ```C++
  template<typename T>
  using VVF = std::vector<VF<T>>;        // feature map, defined in test_utils.h
  
  TEST(convolution_f32_fw_gpu, basic_convolution3D_no_bias) {
      //  data is similar as in basic_convolution_no_bias
      //  Filter : 2x3x1
      //  Stride : 2x1x1
      //  Input  : 4x5x1
      //  Output : 2x3x1
      
      // Get cldnn::engine
      auto& engine = get_test_engine();
      
      // Generate input, weights, and expected output
      auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 5, 4 } });
      auto weights = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 3, 2 } });
      set_values(input, {
          1.0f, 2.0f, 3.0f, 4.0f, 5.0f,
          2.0f, 2.0f, 3.0f, 4.0f, 6.0f, 
          3.0f, 3.0f, 3.0f, 5.0f, 1.0f, 
          1.0f, 1.0f, 1.0f, 1.0f, 1.0f });
      set_values(weights, {
          1.0f, 2.0f, 1.0f,
          2.0f, 1.0f, 2.0f });
      VVF<float> output_vec = {
          { 20.0f, 27.0f, 38.0f },
          { 17.0f, 19.0f, 19.0f } };
      
      // Create topology
      topology topology(
          input_layout("input", input->get_layout()),
          data("weights", weights),
          convolution("conv", "input", { "weights" }, { 1, 1, 1, 2 })); // Set stride {1, 1, 1, 2}
      
      // Create and execute network
      network network(engine, topology);
      network.set_input_data("input", input);
      auto outputs = network.execute();
      
      // Check test result by comparing expected data
      EXPECT_EQ(outputs.size(), size_t(1));
      EXPECT_EQ(outputs.begin()->first, "conv");
      auto output_memory = outputs.at("conv").get_memory();
      auto output_layout = output_memory->get_layout();
      cldnn::mem_lock<float> output_ptr(output_memory, get_test_stream());
      EXPECT_EQ(output_layout.format, format::bfyx);
      for (int y = 0; y < y_size; ++y) {
          for (int x = 0; x < x_size; ++x) {
              EXPECT_EQ(output_vec[y][x], output_ptr[y * x_size + x]);
          }
      }
  }
  ```

#### fusions

- It is implemented based on TEST_P because there are many cases where multiple layouts are tested in the same topology
- If the fusing test class is already existed, you can use it. otherwise, you should make new fusing test class which is inherited [BaseFusingTest](https://github.com/openvinotoolkit/openvino/blob/aded1a2c703fab75a93aaffbf5d7b0585a9d3ac4/src/plugins/intel_gpu/tests/fusions/fusion_test_common.hpp#L19)
  - The new fusing test class should create the following three methods
    - **execute**: Create fused / non fused networks and call *compare* method after setting input
    - **get_input_layout**: Construct input layout by test params
    - **get_per_channel_layout**: Create layout has only one channel. it is used for scale data

    ```C++
    class ConvFusingTest : public BaseFusingTest<convolution_test_params> {
    public:
        void execute(convolution_test_params& p) {
            auto input_prim = get_mem(get_input_layout(p));
            network network_not_fused(this->engine, this->topology_non_fused, bo_not_fused);
            network network_fused(this->engine, this->topology_fused, bo_fused);
            network_fused.set_input_data("input", input_prim);
            network_not_fused.set_input_data("input", input_prim);
            compare(network_not_fused, network_fused, p);
            auto find_conv = [](primitive_info& p) -> bool {
                if (p.original_id == "conv_prim")
                    return true;
                return false;
            };
            auto pi_fused = network_fused.get_primitives_info();
            auto info_fused = std::find_if(pi_fused.begin(), pi_fused.end(), find_conv);
            if (info_fused != pi_fused.end())
                std::cout << "kernel: " << info_fused->kernel_id << std::endl;
        }
        layout get_input_layout(convolution_test_params& p) {
            auto pad = p.pad;
            std::vector<int> pad_ = { 0, 0, pad.spatial[0], pad.spatial[1] };
            return layout{ p.data_type, p.input_format, p.in_shape, padding{ pad_ } };
        }
        layout get_per_channel_layout(convolution_test_params& p) {
            return layout{ p.default_type, p.default_format, tensor{1, p.out_shape.feature[0], 1, 1} };
        }
    };
    ```

- Create test case using TEST_P
  - You can make the desired networks using create_topologies. 
  ![image-20220326010242344](https://user-images.githubusercontent.com/30511605/160246105-36b01baf-1811-40ee-a497-778f23961649.png)

  - For example, if you design the networks like the one above, you can make the test code as follow

    ```c++
    class conv_fp32_multi_eltwise_4_clamp : public ConvFusingTest {};
    TEST_P(conv_fp32_multi_eltwise_4_clamp, basic) {
        if (engine.get_device_info().supports_immad) {
            return;
        }
        auto p = GetParam();
        create_topologies(
            input_layout("input", get_input_layout(p)),
            data("eltwise1_data", get_mem(get_output_layout(p))),
            data("eltwise2_data", get_mem(get_output_layout(p))),
            data("eltwise4_data", get_mem(get_output_layout(p))),
            data("bias", get_mem(get_bias_layout(p))),
            data("weights", get_mem(get_weights_layout(p))),
            convolution("conv_prim", "input", { "weights" }, { "bias" }, p.groups, p.stride, p.pad, p.dilation),
            eltwise("eltwise1_add", "conv_prim", "eltwise1_data", eltwise_mode::sum),
            activation("activation", "eltwise1_add", activation_func::clamp, { 0.5f, 2.5f }),
            eltwise("eltwise2_mul", "activation", "conv_prim", eltwise_mode::prod),
            eltwise("eltwise3_div", "eltwise2_mul", "eltwise2_data", eltwise_mode::prod),
            eltwise("eltwise4_add", "eltwise3_div", "eltwise4_data", eltwise_mode::sum),
            reorder("reorder_bfyx", "eltwise4_add", p.default_format, data_types::f32)
        );
        implementation_desc conv_impl = { format::b_fs_yx_fsv16, "" };
        bo_fused.set_option(build_option::force_implementations({ { "conv_prim", conv_impl } }));
        tolerance = 1e-5f;
        execute(p);
    }
    
    ```

  - If you want to change some node's layout format to specific format, you can change it using *build_option::force_implementations*.
    - In the same codes, *conv_prim* is set to *format::b_fs_yx_fsv16* by *build_option::force_implementations*
  - *tolerance* is used as to threshold to check whether or not output result are same between fused network and non fused network in *compare* function.

    ```c++
    ASSERT_NEAR(ref[i], output_ptr[i], tolerance) << "i = " << i;
    ```
  
- After the test case is implemented, use INSTANTIATE_TEST_SUITE_P to set the test suite for each parameter case as follows. 

  - Check all variables in *convolution_test_params* to make CASE_CONV_FP32_2. 
    - In *convolution_test_params*, all tensor, format, and data_types are used in common in all convolution fusing tests. So you can define CASE_CONV_FP32_2 with all variables except *expected_fused_primitives* and *expected_not_fused_primitives*

```c++
struct convolution_test_params {
    tensor in_shape;
    tensor out_shape;
    tensor kernel;
    tensor stride;
    tensor pad;
    tensor dilation;
    uint32_t groups;
    data_types data_type;
    format input_format;
    data_types weights_type;
    format weights_format;
    data_types default_type;
    format default_format;
    size_t expected_fused_primitives;
    size_t expected_not_fused_primitives;
};


// in_shape; out_shape; kernel; stride; pad; dilation; groups; data_type; input_format; weights_type; weights_format; default_type; default_format;
#define CASE_CONV_FP32_2 { 1, 16, 4, 5 }, { 1, 32, 2, 3 }, { 1, 1, 3, 3 }, tensor{ 1 }, tensor{ 0 }, tensor{ 1 }, 1, data_types::f32, format::b_fs_yx_fsv16, data_types::f32, format::os_is_yx_isv16_osv16, data_types::f32, format::bfyx


INSTANTIATE_TEST_SUITE_P(fusings_gpu, conv_fp32_scale, ::testing::ValuesIn(std::vector<convolution_test_params>{
    convolution_test_params{ CASE_CONV_FP32_2, 2, 3 }, // CASE_CONV_FP32_2, # of fused executed primitives, # of non fused networks
    convolution_test_params{ CASE_CONV_FP32_3, 2, 3 },
}));
```


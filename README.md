# npu samples


## 一、 目录说明
# samples 目录说明

本目录 (`samples`) 用于存放各类 API 和模型的使用示例代码，旨在提供快速上手和参考。以下是目录结构和内容的详细说明。

---

## 目录结构概览
```plaintext
samples
├── api_tutorial                      # 用于存放各类 API 的使用示例代码
│   ├── async_forward                    # 异步执行和同步执行api用例
│   ├── binary_input                     # 读取二进制输入文件api用例
│   ├── custom_abs                       # 自定义算子api用例
│   ├── ortm_run_model                   # 通用api用例(静态库)
│   ├── sample_shared_lib                # 通用api用例(共享库)
│   ├── stride_align                     # stride对齐api用例
│   └── yuv420sp_input                   # 读取yuv420sp输入数据api用例
├── app                                # 用于存放各类模型应用
├── avp_server                         # 用于存放板端服务工具
├── build.sh                           # 编译脚本
├── cmake                              # 存放cmake编译文件
├── CMakeLists.txt                     # camke
├── data                               # 存放模型和数据集
├── README.md                          # 本文件
├── sample_utils                       # 通用代码文件
├── script                             # 脚本文件
└── third_party                        # 第三方库
```

## 二、 sample编译

```
cd sdk
./build.sh
# npu编译产物集成路径(包含ko, libs, sample可执行文件)：
sdk/build/main/component/media/npu/
```
编译sample生成的可执行文件同时也可以通过执行以下命令得到：（推荐方法）
```
在具体用例路径下执行./00_build.sh编译，以yolov5为例：
```
cd sdk/main/component/media/npu/samples/app/vision_2d/mod/yolov5/
./00_build.sh
```

## 三、 sample执行

在板端环境下，kernel module和libs已经集成到sdk镜像中，无需做重复操作；
由于部分sample存在第三方库依赖，建议在sample整编后，使用各自用例路径下的01_inference.sh执行；或手动对环境变量进行调整。（以yolov5执行为例）
```
cd sdk/main/component/media/npu/samples/app/vision_2d/mod/yolov5/
./01_inference.sh
```

## 四、 执行结果
各sample在代码中都已实现相关后处理，对信息进行显示输出，以yolov5为例
```
yolov5在执行结束后会打印如下日志结果信息，包含标签，置信度，框坐标信息，并且在成功执行后会对原图像进行画框处理。

infer result:
class_id is: 2, conf is: 0.406677, rect[x1,y1,x2,y2] is: [201.625000, 268.625000, 234.625000, 294.375000]
class_id is: 2, conf is: 0.444092, rect[x1,y1,x2,y2] is: [299.000000, 266.500000, 318.750000, 285.500000]
class_id is: 2, conf is: 0.521332, rect[x1,y1,x2,y2] is: [229.750000, 269.250000, 255.000000, 288.250000]
class_id is: 2, conf is: 0.546204, rect[x1,y1,x2,y2] is: [250.625000, 269.375000, 268.375000, 285.875000]
class_id is: 2, conf is: 0.786713, rect[x1,y1,x2,y2] is: [313.000000, 237.000000, 431.250000, 333.500000]
class_id is: 2, conf is: 0.792847, rect[x1,y1,x2,y2] is: [266.375000, 264.000000, 299.375000, 293.000000]
class_id is: 2, conf is: 0.846985, rect[x1,y1,x2,y2] is: [424.750000, 265.000000, 503.500000, 304.000000]
class_id is: 2, conf is: 0.858887, rect[x1,y1,x2,y2] is: [48.375000, 231.000000, 217.875000, 352.750000]
class_id is: 2, conf is: 0.894775, rect[x1,y1,x2,y2] is: [495.500000, 242.375000, 638.250000, 338.875000]
```

#### 注意事项
1. 在sdk/main/component/media/npu/samples各级目录下生成的可执行文件，默认执行路径为该路径，如有需要可加上-m/-i执行模型/输入路径，或在对应main.c中修改相关路径。
2. 执行
```
cat /proc/omp/ot_avp_npu        #查看第一行中version后的npu版本是否正确
```
3. 执行编译生成的ortm_run_model，查看日志打印，检查lib版本是否正确，相关日志：
```
Info  ot_avp_npu_init:123 NPU Board Version: x.xx.x
```

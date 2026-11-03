# avp_server

## 用法
| HTTP方法 | 路径 | 描述 |
| :---  | :--- | :--- |
| GET   | /version | 获取驱动版本号 |
| GET   | /device  | 获取设备信息，如npu利用率，核数，平台 |
| POST  | /init             | 初始化NPU |
| POST  | /init/profiling   | 初始化NPU，使能profiling |
| POST  | /init/dump        | 初始化NPU，使能dump |
| POST  | /deinit           | 去初始化NPU |
| POST  | /model   | 加载模型, 返回模型ID |
| GET   | /model   | 获取已经加载的模型列表，包含加载ID以及name |
| GET   | /model/:model_id | 获取该模型的输入输出信息，包含dtype和shape |
| PUT   | /model/model_id | 单帧推理，多输入通过多个file来传递，多输出会合并在一起，作为http response返回，需要在外部做多输出的拆分 |
| PUT   | /model/dump/model_id | 单帧dump模式，多输入通过多个file来传递，需要指定上板的dump路径，返回文件路径列表
| PUT   | /model/profiling/model_id | profiling模式，返回csv文件路径
| PUT   | /model/perf/model_id | perf模式，返回模型执行时间
| GET   | /files/one_file_path | 获取指定文件的内容, headers中保存file_path字段
| DELETE| /files/one_file_path | 删除指定文件
| DELETE| /model/model_id | 卸载已经加载好的模型

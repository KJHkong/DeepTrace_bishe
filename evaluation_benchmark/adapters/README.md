# Classification adapter contract

`load_adapter(config)`支持TorchScript或显式`{"kind":"plugin","factory":"your_module:make_adapter"}`。factory接收配置，返回有`score(path, frame)`方法的对象；frame不含GT。返回`{"score": finite_float_0_to_1, "preprocessing": {...}, "metadata": {...}}`，其中score是FAKE分数。元数据必须JSON可序列化且不得含图片payload/密钥/内部思考。可用对象metadata保存模型、版本、权重、训练暴露身份。

超时抛TimeoutError，Runner保留UNKNOWN_OUTCOME并禁止自动重试；其他异常保留ERROR，无效分数INVALID，不默认为REAL。Runner核验SHA、严格聚合并记录模型调用。预处理遵守模型自身要求，不按GT选脸。仅支持确定性单图分类；一Run内同图片SHA的分数/失败可复用。

TorchScript不假定所有公开checkpoint可直接载入。原作者模型需匹配实现和合法权重；不在此包中复制其他项目的模型代码。集成测试的合成小网络仅是接口验收。

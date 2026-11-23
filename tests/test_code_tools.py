# -*- coding: utf-8 -*-
"""auto_research_tools 中 code 子命令迁移工具（tool_gen_*）的测试。

使用桩 LLM（不访问网络与大模型），验证渲染→解析→缓存读写全链路：
python -m pytest 或 python -m unittest。
"""

import json
import tempfile
import unittest
from argparse import Namespace
from unittest.mock import MagicMock

from BookerPaperTool.auto_research_tools import AutoResearchTools
from BookerPaperTool.code_models import FListResult, TasksResult
from BookerPaperTool.auto_research_models import (
    CodePlan, CodeConfig, CodeAnalysis, CodeGen,
)

NEW_TOOLS = [
    "tool_gen_plan", "tool_gen_file_list", "tool_gen_tasks",
    "tool_gen_config", "tool_gen_logic_analysis", "tool_gen_code",
]

_PAPER = "论文：验证一种新型图像分类方法在基准数据集上的表现。"


def _llm_args():
    return Namespace(
        project=tempfile.mkdtemp(prefix="ar_test_"), model="m", retry=1,
        temp=0.0, max_tokens=None, key="k", host=None, user_agent="ua",
        no_stream=True, conn_timeout=60, read_timeout=120,
        repetition_regex="", no_think=False, yes=True,
    )


class _StubLLM:
    """按调用顺序返回预设的生成结果（code 提示词所需格式）。"""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []

    def call_llm_retry(self, user, model, retry=1, temp=0.0,
                       max_tokens=None, parse_output=None):
        self.calls.append(user)
        s = self.payloads[len(self.calls) - 1]
        return parse_output(s) if parse_output else s


def _make_tools(payloads):
    args = _llm_args()
    t = AutoResearchTools(args)
    t.llm = _StubLLM(payloads)
    return t, t.llm


class TestCodeToolRegistration(unittest.TestCase):
    def test_new_tools_registered(self):
        t = AutoResearchTools(_llm_args())
        names = set(t.get_tool_dict().keys())
        for nt in NEW_TOOLS:
            self.assertIn(nt, names)

    def test_new_tools_schemas_present(self):
        t = AutoResearchTools(_llm_args())
        for nt in NEW_TOOLS:
            self.assertIn(nt, t._TOOL_PARAMS)

    def test_tool_defs_valid(self):
        t = AutoResearchTools(_llm_args())
        defs = t.get_tool_defs()
        defs_by_name = {d["function"]["name"]: d for d in defs}
        for nt in NEW_TOOLS:
            d = defs_by_name[nt]
            self.assertEqual(d["type"], "function")
            self.assertTrue(d["function"]["description"])
            self.assertIsInstance(d["function"]["parameters"], dict)


class TestCodeToolChain(unittest.TestCase):
    """桩 LLM 端到端链路：plan→flist→tasks→config→anls→code + 缓存。"""

    def test_full_chain(self):
        payloads = [
            "这是一个详细的复现计划文本。",
            "```json\n" + json.dumps({
                "implementation_approach": "PyTorch 复现",
                "file_list": ["main.py", "model.py"],
                "data_structures_and_interfaces": ["class Main"],  # 单元素可解析
                "program_call_flow": ["M->>MD"],
                "anything_unclear": "无",
            }, ensure_ascii=False) + "\n```",
            "```json\n" + json.dumps({
                "required_packages": ["numpy"],
                "required_other_language_third_party_packages": ["无"],
                "file_descs": ["main.py: 入口"],
                "task_list": ["model.py", "main.py"],
                "full_api_spec": "",
                "shared_knowledge": "共用配置",
                "anything_uncliear": "无需",
            }, ensure_ascii=False) + "\n```",
            "```yaml\ntraining:\n  lr: 0.001\n```",
            "这是 model.py 的逻辑分析。",
            "```python\nimport torch\nclass Model: pass\n```",
        ]
        t, stub = _make_tools(payloads)

        plan = t.tool_gen_plan(_PAPER)
        self.assertIsInstance(plan, CodePlan)
        self.assertTrue(plan.plan)
        plan_str = plan.plan

        flist = t.tool_gen_file_list(_PAPER, plan_str)
        self.assertIsInstance(flist, FListResult)
        self.assertEqual(flist.file_list, ["main.py", "model.py"])
        flist_str = flist.model_dump_json()

        tasks = t.tool_gen_tasks(_PAPER, plan_str, flist_str)
        self.assertIsInstance(tasks, TasksResult)
        self.assertIn("model.py", tasks.task_list)
        tasks_str = tasks.model_dump_json()

        cfg = t.tool_gen_config(_PAPER, plan_str, flist_str, tasks_str)
        self.assertIsInstance(cfg, CodeConfig)
        self.assertIn("lr: 0.001", cfg.config)

        anls = t.tool_gen_logic_analysis(
            _PAPER, plan_str, flist_str, tasks_str,
            cfg.config, "model.py", "定义模型")
        self.assertIsInstance(anls, CodeAnalysis)
        self.assertIn("逻辑分析", anls.analysis)

        code = t.tool_gen_code(
            _PAPER, plan_str, flist_str, tasks_str,
            "none", "model.py", anls.analysis)
        self.assertIsInstance(code, CodeGen)
        self.assertIn("class Model", code.code)

        self.assertEqual(len(stub.calls), 6)

    def test_cache_prevents_second_llm_call(self):
        payloads = ["计划A", "计划B"]  # 第二个不应被消费
        t, stub = _make_tools(payloads)
        t.tool_gen_plan(_PAPER)
        n0 = len(stub.calls)
        t.tool_gen_plan(_PAPER)
        self.assertEqual(len(stub.calls), n0)


if __name__ == "__main__":
    unittest.main()
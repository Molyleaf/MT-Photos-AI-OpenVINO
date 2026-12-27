from __future__ import annotations

import json
import os
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"
TEXT_CLIP_APP_DIR = PROJECT_ROOT / "text-clip" / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from bootstrap import TextClipProxySettings
from models.insightface import _device_matches_expected, _select_ort_openvino_ep_devices
from models.runtime_settings import load_execution_control_settings
from text_clip_proxy import TextClipProxyClient


class ModernizationAndRegressionTests(unittest.IsolatedAsyncioTestCase):
    def test_runtime_settings_reads_env_dynamically_and_guards_startup_timeout(self) -> None:
        with patch.dict(
            os.environ,
            {
                "INFERENCE_TASK_TIMEOUT": "10",
                "INFERENCE_EXEC_TIMEOUT": "10",
                "OCR_EXEC_TIMEOUT": "35",
                "NON_TEXT_WORKER_STARTUP_TIMEOUT": "",
            },
            clear=False,
        ):
            settings = load_execution_control_settings()

        self.assertEqual(10, settings.execution_timeout_seconds)
        self.assertEqual(35, settings.ocr_execution_timeout_seconds)
        self.assertGreaterEqual(settings.worker_startup_timeout_seconds, 35.0)

    def test_importing_runtime_stays_lazy_and_disables_telemetry_and_albumentations_check(self) -> None:
        probe_code = (
            "import json, os, sys; "
            f"sys.path.insert(0, {str(APP_DIR)!r}); "
            "import bootstrap; "
            "import models.runtime; "
            "print(json.dumps({"
            "'no_albu': os.environ.get('NO_ALBUMENTATIONS_UPDATE'), "
            "'ov_optout': os.environ.get('OPENVINO_TELEMETRY_OPTOUT'), "
            "'loaded': [m for m in ('insightface', 'albumentations', 'onnxruntime', 'onnx', 'rapidocr') if m in sys.modules]"
            "}))"
        )
        env = dict(os.environ)
        env.pop("NO_ALBUMENTATIONS_UPDATE", None)
        env.pop("OPENVINO_TELEMETRY_OPTOUT", None)
        completed = subprocess.run(
            [sys.executable, "-c", probe_code],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        self.assertEqual("1", payload["no_albu"])
        self.assertEqual("1", payload["ov_optout"])
        self.assertEqual([], payload["loaded"])

    async def test_text_clip_proxy_async_forwards_and_handles_errors(self) -> None:
        captured: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["api_key"] = request.headers.get("api-key")
            captured["content_type"] = request.headers.get("content-type")
            captured["body"] = request.content
            return httpx.Response(200, json={"result": ["0.1000000000000000"]})

        transport = httpx.MockTransport(handler)
        settings = TextClipProxySettings(
            server_url="http://text-clip.local:8061",
            api_key="secret-key",
            request_timeout_seconds=5.0,
        )
        async with httpx.AsyncClient(transport=transport) as http_client:
            proxy = TextClipProxyClient(
                settings,
                api_key_header_name="api-key",
                http_client=http_client,
            )
            result = await proxy.forward_request_async(
                b'{"text":"hello"}',
                content_type="application/json",
            )

        self.assertEqual({"result": ["0.1000000000000000"]}, result)
        self.assertEqual("http://text-clip.local:8061/clip/txt", captured["url"])
        self.assertEqual("secret-key", captured["api_key"])
        self.assertEqual("application/json", captured["content_type"])
        self.assertEqual(b'{"text":"hello"}', captured["body"])

    async def test_text_clip_proxy_async_reports_timeout(self) -> None:
        def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        transport = httpx.MockTransport(timeout_handler)
        settings = TextClipProxySettings(
            server_url="http://text-clip.local:8061",
            api_key="no-key",
            request_timeout_seconds=2.5,
        )
        async with httpx.AsyncClient(transport=transport) as http_client:
            proxy = TextClipProxyClient(
                settings,
                api_key_header_name="api-key",
                http_client=http_client,
            )
            with self.assertRaisesRegex(RuntimeError, "独立 Text-CLIP 服务请求超时"):
                await proxy.forward_request_async(b'{"text":"hi"}', content_type=None)

    def test_plugin_ep_device_selection_and_matching(self) -> None:
        fake_gpu = types.SimpleNamespace(
            ep_name="OpenVINOExecutionProvider",
            ep_metadata={"ov_device": "GPU.0"},
        )
        fake_cpu = types.SimpleNamespace(
            ep_name="OpenVINOExecutionProvider",
            ep_metadata={"ov_device": "CPU"},
        )
        fake_ort_both = types.SimpleNamespace(get_ep_devices=lambda: [fake_cpu, fake_gpu])
        fake_ort_cpu_only = types.SimpleNamespace(get_ep_devices=lambda: [fake_cpu])

        devices, names = _select_ort_openvino_ep_devices(
            fake_ort_both, "OpenVINOExecutionProvider", "AUTO"
        )
        self.assertEqual([fake_gpu], devices)
        self.assertEqual(["GPU.0"], names)

        devices_cpu, names_cpu = _select_ort_openvino_ep_devices(
            fake_ort_cpu_only, "OpenVINOExecutionProvider", "AUTO"
        )
        self.assertEqual([fake_cpu], devices_cpu)
        self.assertEqual(["CPU"], names_cpu)

        with self.assertRaisesRegex(RuntimeError, "No silent fallback is allowed"):
            _select_ort_openvino_ep_devices(
                fake_ort_cpu_only, "OpenVINOExecutionProvider", "GPU"
            )

        self.assertTrue(_device_matches_expected("GPU.0", "GPU"))
        self.assertTrue(_device_matches_expected("CPU", "CPU"))
        self.assertFalse(_device_matches_expected("CPU", "GPU"))

    def test_text_clip_bert_tokenizer_works_without_six_and_preserves_tokens(self) -> None:
        probe_code = (
            "import importlib.util, json, sys; "
            f"p = {str(TEXT_CLIP_APP_DIR / 'models' / 'QA-CLIP' / 'clip' / 'bert_tokenizer.py')!r}; "
            "spec = importlib.util.spec_from_file_location('bert_tok_test', p); "
            "mod = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(mod); "
            "tok = mod.FullTokenizer(); "
            "sample = '一只可爱的橘猫 in Tokyo! Café 2026'; "
            "tokens = tok.tokenize(sample); "
            "ids = tok.convert_tokens_to_ids(tokens); "
            "print(json.dumps({"
            "'has_six': 'six' in sys.modules, "
            "'vocab_size': tok.vocab_size(), "
            "'pad': tok.vocab['[PAD]'], 'cls': tok.vocab['[CLS]'], 'sep': tok.vocab['[SEP]'], "
            "'tokens': tokens, 'ids': ids, "
            "'bytes_ok': mod.convert_to_unicode(b'hello') == 'hello'"
            "}, ensure_ascii=False))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", probe_code],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        self.assertFalse(payload["has_six"])
        self.assertEqual(21128, payload["vocab_size"])
        self.assertEqual(0, payload["pad"])
        self.assertEqual(101, payload["cls"])
        self.assertEqual(102, payload["sep"])
        self.assertTrue(payload["bytes_ok"])
        self.assertEqual(
            ["一", "只", "可", "爱", "的", "橘", "猫", "in", "tokyo", "!", "cafe", "202", "##6"],
            payload["tokens"],
        )
        self.assertEqual(len(payload["tokens"]), len(payload["ids"]))


if __name__ == "__main__":
    unittest.main()

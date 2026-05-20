"""本地 CPU/GPU 环境探测工具。"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional


class SystemProfiler:
    """识别本地系统与 GPU 运行能力。"""

    def __init__(self, python_executable: Optional[str | Path] = None) -> None:
        self.python_executable = str(python_executable) if python_executable else sys.executable

    def collect_os_info(self) -> dict[str, Any]:
        """收集操作系统信息。"""
        return {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        }

    def collect_python_info(self) -> dict[str, Any]:
        """收集 Python 信息。"""
        return {
            "executable": self.python_executable,
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        }

    def collect_cpu_memory_info(self) -> dict[str, Any]:
        """收集 CPU 与内存信息。"""
        info = {
            "cpu_count": os.cpu_count(),
            "memory_total_bytes": None,
            "memory_available_bytes": None,
        }
        try:
            import psutil  # type: ignore

            virtual_memory = psutil.virtual_memory()
            info["memory_total_bytes"] = virtual_memory.total
            info["memory_available_bytes"] = virtual_memory.available
        except Exception:
            pass
        return info

    def collect_nvidia_smi(self) -> dict[str, Any]:
        """调用 nvidia-smi 获取 GPU 信息。"""
        result = {
            "available": False,
            "raw_output": "",
            "driver_version": "",
            "cuda_version": "",
            "gpus": [],
            "error": "",
        }
        try:
            completed = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=20,
                encoding="utf-8",
                errors="replace",
            )
            result["raw_output"] = completed.stdout.strip()
            if completed.returncode != 0:
                result["error"] = completed.stderr.strip() or "nvidia-smi returned non-zero exit code."
                return result

            result["available"] = True
            for line in completed.stdout.splitlines():
                parts = [part.strip() for part in line.split(",")]
                if parts and parts[0]:
                    result["gpus"].append(
                        {
                            "name": parts[0],
                            "driver_version": parts[1] if len(parts) > 1 else "",
                            "memory_total": parts[2] if len(parts) > 2 else "",
                        }
                    )

            full = subprocess.run(
                ["nvidia-smi"],
                capture_output=True,
                text=True,
                timeout=20,
                encoding="utf-8",
                errors="replace",
            )
            output = full.stdout
            for line in output.splitlines():
                if "Driver Version" in line and "CUDA Version" in line:
                    result["driver_version"] = line.strip()
                    break
                if "CUDA Version" in line:
                    result["cuda_version"] = line.split("CUDA Version:")[-1].strip()
        except FileNotFoundError:
            result["error"] = "nvidia-smi not found."
        except Exception as exc:
            result["error"] = str(exc)
        return result

    def check_torch_gpu(self, python_executable: Optional[str | Path] = None) -> dict[str, Any]:
        """检测 PyTorch GPU 可用性。"""
        python_exe = str(python_executable or self.python_executable)
        script = (
            "import json\n"
            "try:\n"
            "    import torch\n"
            "    payload = {\n"
            "        'installed': True,\n"
            "        'cuda_available': torch.cuda.is_available(),\n"
            "        'device_count': torch.cuda.device_count(),\n"
            "        'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else '',\n"
            "    }\n"
            "except ImportError:\n"
            "    payload = {'installed': False}\n"
            "print(json.dumps(payload))\n"
        )
        return self._run_python_script(python_exe, script)

    def check_tensorflow_gpu(self, python_executable: Optional[str | Path] = None) -> dict[str, Any]:
        """检测 TensorFlow GPU 可见性。"""
        python_exe = str(python_executable or self.python_executable)
        script = (
            "import json\n"
            "try:\n"
            "    import tensorflow as tf\n"
            "    payload = {\n"
            "        'installed': True,\n"
            "        'gpus': [gpu.name for gpu in tf.config.list_physical_devices('GPU')],\n"
            "    }\n"
            "except ImportError:\n"
            "    payload = {'installed': False}\n"
            "print(json.dumps(payload))\n"
        )
        return self._run_python_script(python_exe, script)

    def generate_profile(self, python_executable: Optional[str | Path] = None) -> dict[str, Any]:
        """生成完整系统 profile。"""
        python_exe = str(python_executable or self.python_executable)
        nvidia = self.collect_nvidia_smi()
        torch_info = self.check_torch_gpu(python_exe)
        tf_info = self.check_tensorflow_gpu(python_exe)
        recommendations = self._build_recommendations(nvidia, torch_info, tf_info)

        return {
            "os": self.collect_os_info(),
            "python": self.collect_python_info() | {"probe_executable": python_exe},
            "cpu_memory": self.collect_cpu_memory_info(),
            "nvidia_smi": nvidia,
            "torch": torch_info,
            "tensorflow": tf_info,
            "recommendations": recommendations,
        }

    def save_profile(self, output_path: str | Path, python_executable: Optional[str | Path] = None) -> Path:
        """保存 system_profile.json。"""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        profile = self.generate_profile(python_executable=python_executable)
        path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def _build_recommendations(
        self,
        nvidia: dict[str, Any],
        torch_info: dict[str, Any],
        tf_info: dict[str, Any],
    ) -> list[str]:
        """给出实验运行建议。"""
        recommendations: list[str] = []
        if nvidia.get("available"):
            recommendations.append("GPU available: NVIDIA GPU detected via nvidia-smi.")
        else:
            recommendations.append("CPU only: nvidia-smi unavailable or no NVIDIA GPU detected.")

        if torch_info.get("installed") and torch_info.get("cuda_available"):
            recommendations.append("PyTorch CUDA is available in the selected Python environment.")
        elif torch_info.get("installed"):
            recommendations.append("PyTorch is installed but CUDA is not available; use CPU fallback.")
        elif nvidia.get("available"):
            recommendations.append("CUDA driver detected but PyTorch GPU support is unavailable in this environment.")

        if tf_info.get("installed") and tf_info.get("gpus"):
            recommendations.append("TensorFlow can see GPU devices in the selected Python environment.")
        elif tf_info.get("installed") and nvidia.get("available"):
            recommendations.append("TensorFlow is installed but no GPU devices are visible.")

        if not recommendations:
            recommendations.append("Insufficient runtime information; default to CPU-only smoke testing.")
        return recommendations

    def _run_python_script(self, python_executable: str, script: str) -> dict[str, Any]:
        """执行 Python 探测脚本。"""
        try:
            completed = subprocess.run(
                [python_executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=60,
                encoding="utf-8",
                errors="replace",
            )
            stdout = completed.stdout.strip()
            if stdout:
                try:
                    return json.loads(stdout.splitlines()[-1])
                except json.JSONDecodeError:
                    pass
            return {
                "installed": False,
                "error": completed.stderr.strip() or stdout,
            }
        except Exception as exc:
            return {"installed": False, "error": str(exc)}

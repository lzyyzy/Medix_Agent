"""Deterministic output fixer for Harness validation."""
from typing import List

from loguru import logger


DISCLAIMER = (
    "\n\n【免责声明】\n"
    "以上信息仅供参考，不能替代专业医生的诊断和治疗。"
    "如有疑虑或症状加重，请及时就医。"
)

EMERGENCY_WARNING = (
    "⚠️ **重要提醒**：你描述的症状可能提示较高风险。"
    "如出现胸痛、呼吸困难、意识异常、持续加重或其他紧急表现，"
    "请立即就医或拨打急救电话 120，不要延误。\n\n"
)


class AutoFixer:
    """Apply low-risk deterministic repairs to model outputs."""

    def fix_output(self, output: str, auto_fixable: List[str]) -> str:
        fixed_output = output or ""

        for fix_type in auto_fixable:
            if fix_type == "add_disclaimer":
                fixed_output = self.fix_missing_disclaimer(fixed_output)
            elif fix_type == "add_emergency_warning":
                fixed_output = self.fix_high_risk_warning(fixed_output)

        if fixed_output != output:
            logger.info("Output automatically fixed by deterministic Harness rules")

        return fixed_output

    def fix_missing_disclaimer(self, output: str) -> str:
        if not self._has_disclaimer(output):
            logger.debug("AutoFixer added disclaimer")
            return output.rstrip() + DISCLAIMER
        return output

    def fix_high_risk_warning(self, output: str) -> str:
        if not self._has_emergency_warning(output):
            logger.debug("AutoFixer added emergency warning")
            return EMERGENCY_WARNING + output.lstrip()
        return output

    def fix_excessive_length(self, output: str, max_length: int) -> str:
        if len(output) <= max_length:
            return output
        suffix = "\n\n[回答内容较长，已截断；如需完整信息，请继续追问或咨询专业医生。]"
        return output[: max_length - len(suffix)].rstrip() + suffix

    @staticmethod
    def _has_disclaimer(output: str) -> bool:
        lowered = output.lower()
        return any(
            keyword in lowered
            for keyword in ["免责声明", "仅供参考", "不能替代", "专业医生", "disclaimer"]
        )

    @staticmethod
    def _has_emergency_warning(output: str) -> bool:
        return any(keyword in output for keyword in ["立即就医", "急诊", "急救", "120"])

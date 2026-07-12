"""
Module A 多源汇率爬取器。

支持 exchangerate-api、frankfurter、fawazahmed0 三个数据源，
统一输出格式，主备自动切换，全源并行爬取用于交叉验证。
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import requests

# 让本文件独立可运行
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.config_loader import load_config


logger = logging.getLogger(__name__)


class FetchError(Exception):
    """汇率获取失败的统一异常。"""

    def __init__(self, message: str, error_type: str, source_api: str) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.source_api = source_api


class MultiSourceFetcher:
    """多源汇率爬取器：统一接口，自动故障转移，支持交叉验证。"""

    SOURCES: dict[str, dict[str, Any]] = {
        "exchangerate": {
            "priority": 1,
            "needs_key": False,
        },
        "frankfurter": {
            "priority": 2,
            "needs_key": False,
        },
        "fawazahmed0": {
            "priority": 3,
            "needs_key": False,
        },
    }

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config if config is not None else load_config()
        self.module_cfg = cfg["module_a"]
        self.fetch_cfg = self.module_cfg["fetch"]
        self.base = self.fetch_cfg["base_currency"]
        self.targets = list(self.fetch_cfg["target_currencies"])
        self.timeout = int(self.fetch_cfg.get("timeout", 10))
        self.retry_times = int(self.fetch_cfg.get("retry_times", 3))
        self.rate_limit_seconds = 1.0

        self.source_cfg = self.module_cfg.get("sources", {})

        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "FinGuard-AI/0.1.0 (Financial Data Monitoring; "
                    "https://github.com/example/finguard-ai)"
                ),
                "Accept": "application/json",
            }
        )

    def fetch_all(
        self, base: str | None = None, targets: list[str] | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        """
        并行爬取所有启用源，返回每个源的结果。

        Returns:
            {source_name: [rate_record, ...]}
        """
        base = base or self.base
        targets = targets or self.targets

        enabled_sources = [
            name
            for name, cfg in sorted(
                self.SOURCES.items(), key=lambda x: x[1]["priority"]
            )
            if self.source_cfg.get(name, {}).get("enabled", True)
        ]

        results: dict[str, list[dict[str, Any]]] = {}
        with ThreadPoolExecutor(max_workers=len(enabled_sources)) as executor:
            future_to_source = {
                executor.submit(self._fetch_from_source, src, base, targets): src
                for src in enabled_sources
            }
            for future in as_completed(future_to_source):
                source = future_to_source[future]
                try:
                    records = future.result()
                    results[source] = records
                    logger.info(f"Source {source} returned {len(records)} rates")
                except FetchError as exc:
                    logger.warning(
                        f"Source {exc.source_api} failed ({exc.error_type}): {exc}"
                    )
                    results[source] = []

        return results

    def fetch_with_fallback(
        self, base: str | None = None, targets: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """
        按优先级串行爬取，主源失败自动降级到备源。

        Returns:
            带 source_api 标记的汇率记录列表。
        """
        base = base or self.base
        targets = targets or self.targets

        ordered_sources = sorted(
            self.SOURCES.items(),
            key=lambda x: x[1]["priority"],
        )

        errors: list[FetchError] = []
        for source_name, _ in ordered_sources:
            if not self.source_cfg.get(source_name, {}).get("enabled", True):
                continue

            try:
                records = self._fetch_from_source(source_name, base, targets)
                logger.info(
                    f"Fetched {len(records)} rates from {source_name} (fallback)"
                )
                return records
            except FetchError as exc:
                errors.append(exc)
                logger.warning(
                    f"Source {exc.source_api} failed ({exc.error_type}): {exc}"
                )
                time.sleep(self.rate_limit_seconds)

        error_summary = " | ".join(
            f"{e.source_api}:{e.error_type}" for e in errors
        )
        raise FetchError(
            f"All exchange rate sources failed: {error_summary}",
            error_type="ALL_SOURCES_FAILED",
            source_api="all",
        )

    def _fetch_from_source(
        self, source_name: str, base: str, targets: list[str]
    ) -> list[dict[str, Any]]:
        """从单个数据源获取汇率，失败时抛出 FetchError。"""
        if source_name == "exchangerate":
            return self._fetch_exchangerate(base, targets)
        if source_name == "frankfurter":
            return self._fetch_frankfurter(base, targets)
        if source_name == "fawazahmed0":
            return self._fetch_fawazahmed0(base, targets)
        raise FetchError(
            f"Unknown source: {source_name}",
            error_type="CONFIG_ERROR",
            source_api=source_name,
        )

    def _fetch_exchangerate(
        self, base: str, targets: list[str]
    ) -> list[dict[str, Any]]:
        """从 exchangerate-api.com 获取汇率。"""
        url = self._build_url("exchangerate", base, targets)
        data = self._request_with_retry("exchangerate", url)
        timestamp = self._parse_date(data.get("date"))
        return self._build_records(data.get("rates", {}), base, targets, "exchangerate", timestamp)

    def _fetch_frankfurter(
        self, base: str, targets: list[str]
    ) -> list[dict[str, Any]]:
        """从 frankfurter.app 获取汇率。"""
        url = self._build_url("frankfurter", base, targets)
        data = self._request_with_retry("frankfurter", url)
        timestamp = self._parse_date(data.get("date"))
        return self._build_records(data.get("rates", {}), base, targets, "frankfurter", timestamp)

    def _fetch_fawazahmed0(
        self, base: str, targets: list[str]
    ) -> list[dict[str, Any]]:
        """
        从 fawazahmed0 CDN 获取汇率。

        该 API 返回格式为 1 base = ? target，与 our base 一致时无需反转。
        但当前项目 base 是 CNY，而 CDN 对 CNY 支持可能不稳定，因此策略是：
        先尝试请求 CNY；若失败或缺数据，则请求 USD 并将结果反转为 CNY base。
        """
        source_name = "fawazahmed0"
        url = self._build_url(source_name, base, targets)
        try:
            data = self._request_with_retry(source_name, url)
            rates = self._extract_fawazahmed0_rates(data, base)
            timestamp = self._parse_date(data.get("date"))
            return self._build_records(rates, base, targets, source_name, timestamp)
        except FetchError:
            pass

        # 兜底：请求 USD，然后反转汇率
        logger.info("fawazahmed0: falling back to USD base and inverting rates")
        usd_url = self._build_url(source_name, "usd", targets)
        data = self._request_with_retry(source_name, usd_url)
        usd_rates = self._extract_fawazahmed0_rates(data, "USD")
        inverted_rates = {t: 1.0 / v for t, v in usd_rates.items() if v != 0}
        timestamp = self._parse_date(data.get("date"))
        return self._build_records(
            inverted_rates, base, targets, source_name, timestamp
        )

    def _extract_fawazahmed0_rates(
        self, data: dict[str, Any], base: str
    ) -> dict[str, float]:
        """解析 fawazahmed0 响应中的汇率字典。"""
        base_lower = base.lower()
        rates_data = data.get(base_lower, {})
        if not rates_data:
            raise FetchError(
                f"No rates found for base {base}",
                error_type="MISSING_DATA",
                source_api="fawazahmed0",
            )
        return {
            k.upper(): float(v)
            for k, v in rates_data.items()
            if isinstance(v, (int, float, str))
        }

    def _build_url(self, source_name: str, base: str, targets: list[str]) -> str:
        """根据配置构建请求 URL。"""
        cfg = self.source_cfg.get(source_name, {})
        template = cfg.get("url_template")
        if not template:
            raise FetchError(
                f"No URL template for source: {source_name}",
                error_type="CONFIG_ERROR",
                source_api=source_name,
            )

        if source_name == "frankfurter":
            return template.format(base=base, targets=",".join(targets))
        # fawazahmed0 要求 base 小写
        if source_name == "fawazahmed0":
            return template.format(base=base.lower())
        return template.format(base=base)

    def _request_with_retry(
        self, source_name: str, url: str
    ) -> dict[str, Any]:
        """带重试的 HTTP GET 请求。"""
        cfg = self.source_cfg.get(source_name, {})
        timeout = int(cfg.get("timeout", self.timeout))
        last_exc: Exception | None = None

        for attempt in range(1, self.retry_times + 1):
            try:
                time.sleep(self.rate_limit_seconds)
                response = self.session.get(url, timeout=timeout)
                response.raise_for_status()
                return response.json()
            except requests.exceptions.Timeout as exc:
                last_exc = exc
                logger.warning(f"{source_name} timeout (attempt {attempt})")
            except requests.exceptions.HTTPError as exc:
                last_exc = exc
                logger.warning(
                    f"{source_name} HTTP error {exc.response.status_code} (attempt {attempt})"
                )
            except requests.exceptions.ConnectionError as exc:
                last_exc = exc
                logger.warning(f"{source_name} connection error (attempt {attempt})")
            except json.JSONDecodeError as exc:
                last_exc = exc
                logger.warning(f"{source_name} JSON decode error (attempt {attempt})")
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    f"{source_name} unexpected error (attempt {attempt}): {exc}"
                )

        error_type = self._classify_error(last_exc)
        raise FetchError(
            message=f"Failed after {self.retry_times} retries: {last_exc}",
            error_type=error_type,
            source_api=source_name,
        )

    def _build_records(
        self,
        rates: dict[str, Any],
        base: str,
        targets: list[str],
        source_api: str,
        timestamp: datetime,
    ) -> list[dict[str, Any]]:
        """将原始汇率字典转换为统一记录格式。"""
        records: list[dict[str, Any]] = []
        for target in targets:
            rate = rates.get(target)
            if rate is None:
                logger.warning(
                    f"{source_api} missing rate for {base}/{target}, skipping"
                )
                continue
            try:
                rate_value = float(rate)
            except (TypeError, ValueError):
                logger.warning(
                    f"{source_api} invalid rate for {base}/{target}: {rate}"
                )
                continue

            records.append(
                {
                    "currency_pair": f"{base}/{target}",
                    "base": base,
                    "target": target,
                    "rate": rate_value,
                    "timestamp": timestamp.isoformat(),
                    "source_api": source_api,
                }
            )
        return records

    def _parse_date(self, date_str: str | None) -> datetime:
        """解析日期字符串为 UTC 时间。"""
        try:
            if date_str:
                return datetime.strptime(date_str, "%Y-%m-%d").replace(
                    tzinfo=timezone.utc
                )
        except Exception as exc:
            logger.debug(f"Could not parse date '{date_str}': {exc}")
        return datetime.now(timezone.utc)

    @staticmethod
    def _classify_error(exc: Exception | None) -> str:
        """将异常分类为可读的错误类型。"""
        if exc is None:
            return "UNKNOWN"
        if isinstance(exc, requests.exceptions.Timeout):
            return "TIMEOUT"
        if isinstance(exc, requests.exceptions.HTTPError):
            return "HTTP_ERROR"
        if isinstance(exc, requests.exceptions.ConnectionError):
            return "CONNECTION_ERROR"
        if isinstance(exc, json.JSONDecodeError):
            return "JSON_DECODE_ERROR"
        return "UNEXPECTED_ERROR"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    fetcher = MultiSourceFetcher()

    logger.info("=== fetch_with_fallback ===")
    rates = fetcher.fetch_with_fallback()
    for r in rates:
        logger.info(r)

    logger.info("=== fetch_all ===")
    multi = fetcher.fetch_all()
    for source, records in multi.items():
        logger.info(f"{source}: {len(records)} records")
        for r in records[:2]:
            logger.info(f"  {r}")

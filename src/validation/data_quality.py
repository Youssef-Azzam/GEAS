"""Data quality checks for Phase 1 ingestion."""

import pandas as pd
from typing import List, Dict, Any
from src.logging_setup import get_logger

logger = get_logger(__name__)


class DataQualityCheck:
    """Suite of data quality validation checks."""

    @staticmethod
    def check_nulls(df: pd.DataFrame, col: str, max_null_pct: float = 10.0) -> bool:
        """Ensure null percentage is within acceptable range."""
        if col not in df.columns:
            logger.warning(f"Column not found: {col}")
            return False

        null_count = df[col].isna().sum()
        null_pct = (null_count / len(df)) * 100 if len(df) > 0 else 0

        if null_pct <= max_null_pct:
            logger.debug(f"Nulls check PASS for {col}: {null_pct:.2f}%")
            return True
        else:
            logger.warning(
                f"Nulls check FAIL for {col}: {null_pct:.2f}% exceeds {max_null_pct}%"
            )
            return False

    @staticmethod
    def check_duplicates(df: pd.DataFrame, key_cols: List[str]) -> bool:
        """Ensure key columns have no duplicates."""
        if not all(col in df.columns for col in key_cols):
            logger.warning(f"Key columns not found: {key_cols}")
            return False

        duplicates = df.duplicated(subset=key_cols, keep=False).sum()

        if duplicates == 0:
            logger.debug(f"Duplicates check PASS for {key_cols}")
            return True
        else:
            logger.warning(f"Duplicates check FAIL: {duplicates} duplicate rows")
            return False

    @staticmethod
    def check_types(df: pd.DataFrame, schema: Dict[str, str]) -> bool:
        """Validate column types match expected schema."""
        all_match = True

        for col, expected_dtype in schema.items():
            if col not in df.columns:
                logger.warning(f"Column not found: {col}")
                all_match = False
                continue

            actual_dtype = str(df[col].dtype)
            if expected_dtype not in actual_dtype:
                logger.warning(
                    f"Type mismatch for {col}: expected {expected_dtype}, got {actual_dtype}"
                )
                all_match = False

        if all_match:
            logger.debug("Types check PASS")

        return all_match

    @staticmethod
    def check_value_ranges(
        df: pd.DataFrame, col: str, min_val: float, max_val: float
    ) -> bool:
        """Ensure numeric column values are within expected range."""
        if col not in df.columns:
            logger.warning(f"Column not found: {col}")
            return False

        try:
            numeric_col = pd.to_numeric(df[col], errors="coerce")
            out_of_range = (
                (numeric_col < min_val) | (numeric_col > max_val)
            ).sum()

            if out_of_range == 0:
                logger.debug(f"Range check PASS for {col}: [{min_val}, {max_val}]")
                return True
            else:
                logger.warning(
                    f"Range check FAIL for {col}: {out_of_range} values outside [{min_val}, {max_val}]"
                )
                return False
        except Exception as e:
            logger.error(f"Range check error for {col}: {e}")
            return False

    @staticmethod
    def run_full_validation(df: pd.DataFrame, col: str) -> Dict[str, Any]:
        """Run comprehensive validation on a column."""
        result = {
            "column": col,
            "checks": {},
            "passed": True,
        }

        # Basic null check
        null_pct = (df[col].isna().sum() / len(df)) * 100
        result["checks"]["nulls"] = {
            "null_percentage": round(null_pct, 2),
            "passed": null_pct < 20.0,
        }

        # Data type info
        result["checks"]["dtype"] = str(df[col].dtype)

        # Cardinality
        result["checks"]["unique_count"] = df[col].nunique()

        if result["checks"]["nulls"]["passed"]:
            logger.debug(f"Validation for {col}: PASS")
        else:
            logger.warning(f"Validation for {col}: FAIL")
            result["passed"] = False

        return result

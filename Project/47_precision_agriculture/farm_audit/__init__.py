"""farm_audit: small reusable data-audit helpers (packaged as a .whl)."""
__version__ = "0.1.0"


def audit_pandas(df):
    """Quick quality report for a pandas DataFrame."""
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def audit_spark(sdf):
    """Quick quality report for a Spark DataFrame."""
    from pyspark.sql import functions as F
    nulls = sdf.select([F.sum(F.col(c).isNull().cast("int")).alias(c)
                        for c in sdf.columns]).first()
    return {
        "rows": sdf.count(),
        "columns": len(sdf.columns),
        "missing_values": int(sum(v or 0 for v in nulls)),
    }

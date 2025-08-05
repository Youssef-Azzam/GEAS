"""Custom exception hierarchy for Digital Twin Phase 1."""


class DigitalTwinError(Exception):
    """Base exception for Digital Twin."""
    pass


class DataAcquisitionError(DigitalTwinError):
    """Base exception for data acquisition failures."""
    pass


class FileDownloadError(DataAcquisitionError):
    """Raised when file download fails."""
    pass


class ChecksumMismatchError(DataAcquisitionError):
    """Raised when file checksum doesn't match expected value."""
    pass


class PortalAccessError(DataAcquisitionError):
    """Raised when portal API access fails."""
    pass


class DataValidationError(DigitalTwinError):
    """Base exception for data validation failures."""
    pass


class SchemaMismatchError(DataValidationError):
    """Raised when CSV schema doesn't match expected structure."""
    pass


class RowCountError(DataValidationError):
    """Raised when row count is unexpected."""
    pass


class TypeMismatchError(DataValidationError):
    """Raised when column types don't match expected schema."""
    pass


class ConfigurationError(DigitalTwinError):
    """Raised when configuration is invalid or missing."""
    pass

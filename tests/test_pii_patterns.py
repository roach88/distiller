"""Tests for PII pattern matching."""

import re
from pathlib import Path

import yaml
import pytest


@pytest.fixture
def compiled_patterns():
    """Load and compile all PII patterns from config."""
    config_path = Path(__file__).parent.parent / "config" / "pii_patterns.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    compiled = {}
    for name, pattern in config.get("patterns", {}).items():
        compiled[name] = re.compile(pattern)
    return compiled


class TestPatternsCompile:
    def test_all_patterns_compile(self, compiled_patterns):
        """All patterns in pii_patterns.yaml should be valid regex."""
        assert len(compiled_patterns) > 0


class TestEmailPattern:
    def test_matches_email(self, compiled_patterns):
        assert compiled_patterns["email"].search("user@example.com")

    def test_no_false_positive(self, compiled_patterns):
        assert not compiled_patterns["email"].search("this is just text")


class TestPhonePatterns:
    def test_us_phone(self, compiled_patterns):
        assert compiled_patterns["phone_us"].search("(555) 123-4567")

    def test_us_phone_with_country(self, compiled_patterns):
        assert compiled_patterns["phone_us"].search("+1-555-123-4567")

    def test_intl_phone(self, compiled_patterns):
        assert compiled_patterns["phone_intl"].search("+44-2012345678")


class TestSSNPattern:
    def test_matches_ssn(self, compiled_patterns):
        assert compiled_patterns["ssn"].search("123-45-6789")

    def test_no_false_positive(self, compiled_patterns):
        assert not compiled_patterns["ssn"].search("12345-6789")


class TestCreditCardPattern:
    def test_visa(self, compiled_patterns):
        assert compiled_patterns["credit_card"].search("4111-1111-1111-1111")

    def test_mastercard(self, compiled_patterns):
        assert compiled_patterns["credit_card"].search("5500 0000 0000 0004")


class TestIPPattern:
    def test_matches_ipv4(self, compiled_patterns):
        assert compiled_patterns["ipv4_address"].search("192.168.1.1")

    def test_no_false_positive(self, compiled_patterns):
        assert not compiled_patterns["ipv4_address"].search("999.999.999.999")


class TestAPIKeyPatterns:
    def test_anthropic_key(self, compiled_patterns):
        assert compiled_patterns["anthropic_api_key"].search("sk-ant-api03-abcdef1234567890abcdef")

    def test_openai_key(self, compiled_patterns):
        assert compiled_patterns["openai_api_key"].search("sk-abcdefghijklmnopqrstuvwxyz1234567890")

    def test_github_token(self, compiled_patterns):
        assert compiled_patterns["github_token"].search("ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklm")

    def test_aws_key(self, compiled_patterns):
        assert compiled_patterns["aws_access_key"].search("AKIAIOSFODNN7EXAMPLE")


class TestConnectionStringPattern:
    def test_postgres(self, compiled_patterns):
        assert compiled_patterns["db_connection_string"].search("postgres://user:pass@host:5432/db")

    def test_mongodb(self, compiled_patterns):
        assert compiled_patterns["db_connection_string"].search("mongodb+srv://user:pass@cluster.example.com/db")


class TestWebhookPattern:
    def test_slack_webhook(self, compiled_patterns):
        assert compiled_patterns["webhook_url"].search("https://hooks.slack.com/services/T00/B00/abc123")


class TestJWTPattern:
    def test_jwt_token(self, compiled_patterns):
        assert compiled_patterns["jwt_token"].search(
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        )

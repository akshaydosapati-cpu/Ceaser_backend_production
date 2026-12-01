from datetime import timedelta, timezone
from decimal import Decimal
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.models  # noqa: F401
from app.core.config.settings import Settings, settings
from app.core.database.base import Base
from app.models.commercial import UsageLedger
from app.models.growth import CreditLedger, CreditReservation, CreditWallet
from app.models.mixins import utc_now
from app.models.user import User
from app.services.credit_service import CreditService, InsufficientCreditsError, ReservationConflictError
from app.services.usage_ledger_service import UsageLedgerService


@pytest.fixture
def db_session():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    db = factory()
    try:
        yield db
    finally:
        db.close()
        engine.dispose()


def test_early_access_configuration_loading(monkeypatch):
    """Verify CEASER_EARLY_ACCESS_ENABLED configuration defaults and overrides."""
    # Test default is True
    monkeypatch.delenv("CEASER_EARLY_ACCESS_ENABLED", raising=False)
    default_cfg = Settings()
    assert default_cfg.early_access_enabled is True

    # Test explicit True
    monkeypatch.setenv("CEASER_EARLY_ACCESS_ENABLED", "true")
    true_cfg = Settings()
    assert true_cfg.early_access_enabled is True

    # Test explicit False
    monkeypatch.setenv("CEASER_EARLY_ACCESS_ENABLED", "false")
    false_cfg = Settings()
    assert false_cfg.early_access_enabled is False

    # Test "0" parses to False
    monkeypatch.setenv("CEASER_EARLY_ACCESS_ENABLED", "0")
    zero_cfg = Settings()
    assert zero_cfg.early_access_enabled is False


def test_case_1_and_2_zero_credit_user_can_reserve_and_no_balances_deducted(db_session, monkeypatch):
    """Case 1 & 2: Zero-credit authenticated user can reserve with early access enabled, and balances are not deducted."""
    monkeypatch.setattr(settings, "early_access_enabled", True)
    user = User(email="zero-credit@ceaser.local")
    db_session.add(user)
    db_session.commit()

    service = CreditService(db_session)
    wallet = service.wallet(user.id)
    # Drain wallet balance to zero
    wallet.monthly_balance = 0
    wallet.bonus_balance = 0
    wallet.purchased_balance = 0
    wallet.reserved_balance = 0
    db_session.commit()

    # Zero-credit user can reserve without InsufficientCreditsError
    reservation = service.reserve(user.id, "req-zero-1", "ai_conversation", estimate=10)
    assert reservation is not None
    assert reservation.status == "reserved"
    assert reservation.estimated_credits == 10

    # Ensure wallet reserved_balance was NOT modified
    db_session.refresh(wallet)
    assert wallet.reserved_balance == 0
    assert wallet.monthly_balance == 0

    # Settle the reservation
    service.settle(user.id, "req-zero-1", actual=10, meaningful_output=True)
    db_session.refresh(wallet)
    db_session.refresh(reservation)

    # Balances must NOT be deducted
    assert reservation.status == "settled"
    assert wallet.monthly_balance == 0
    assert wallet.reserved_balance == 0

    # No negative ledger entries created
    ledger_entries = db_session.query(CreditLedger).filter_by(user_id=user.id, request_id="req-zero-1").all()
    assert len(ledger_entries) == 0


def test_case_2_positive_balance_not_deducted_during_early_access(db_session, monkeypatch):
    """Case 2: User with existing positive balance does NOT lose credits during early access."""
    monkeypatch.setattr(settings, "early_access_enabled", True)
    user = User(email="positive-credit@ceaser.local")
    db_session.add(user)
    db_session.commit()

    service = CreditService(db_session)
    wallet = service.wallet(user.id)
    initial_monthly = wallet.monthly_balance  # 500 default
    assert initial_monthly > 0

    reservation = service.reserve(user.id, "req-pos-1", "ai_conversation", estimate=5)
    db_session.refresh(wallet)
    # Reserved balance should remain 0 because early access doesn't hold user credits
    assert wallet.reserved_balance == 0

    service.settle(user.id, "req-pos-1", actual=5, meaningful_output=True)
    db_session.refresh(wallet)
    # Monthly balance MUST be completely preserved at 500
    assert wallet.monthly_balance == initial_monthly
    assert wallet.reserved_balance == 0

    # No ledger deductions
    usage_ledgers = db_session.query(CreditLedger).filter_by(user_id=user.id, transaction_type="usage").all()
    assert len(usage_ledgers) == 0


def test_case_3_usage_telemetry_is_recorded(db_session, monkeypatch):
    """Case 3: UsageLedger records telemetry while preserving zero credit charge."""
    monkeypatch.setattr(settings, "early_access_enabled", True)
    user = User(email="telemetry-user@ceaser.local")
    db_session.add(user)
    db_session.commit()

    service = CreditService(db_session)
    reservation = service.reserve(user.id, "req-telem-1", "ai_conversation", estimate=15)

    usage = db_session.query(UsageLedger).filter_by(request_id="req-telem-1").one()
    assert usage.action_type == "chat"
    assert usage.status == "started"
    assert usage.extra_metadata.get("credit_estimate") == 15
    assert usage.extra_metadata.get("early_access") is True

    service.settle(user.id, "req-telem-1", actual=15, meaningful_output=True)
    db_session.refresh(usage)
    assert usage.status == "completed"
    assert usage.extra_metadata.get("credit_charge") == 0
    assert usage.extra_metadata.get("workload_cost") == 15
    assert usage.extra_metadata.get("early_access") is True


def test_case_4_reservation_lifecycle_and_idempotency(db_session, monkeypatch):
    """Case 4: Reservation lifecycle, idempotent reuse, and conflict handling."""
    monkeypatch.setattr(settings, "early_access_enabled", True)
    user = User(email="lifecycle-user@ceaser.local")
    db_session.add(user)
    db_session.commit()

    service = CreditService(db_session)
    # Create reservation
    res1 = service.reserve(user.id, "req-idem-1", "ai_conversation", estimate=2)
    assert res1.status == "reserved"

    # Idempotent re-reserve returns the exact same reservation
    res2 = service.reserve(user.id, "req-idem-1", "ai_conversation", estimate=2, allow_existing=True)
    assert res2.id == res1.id

    # Settle
    settled = service.settle(user.id, "req-idem-1", actual=2)
    assert settled.status == "settled"

    # Idempotent settle returns already settled reservation
    settled_again = service.settle(user.id, "req-idem-1", actual=2)
    assert settled_again.id == res1.id
    assert settled_again.status == "settled"

    # Terminal reservation cannot be re-reserved
    with pytest.raises(ReservationConflictError):
        service.reserve(user.id, "req-idem-1", "ai_conversation", allow_existing=False)


def test_case_5_release_and_settlement_do_not_corrupt_balances(db_session, monkeypatch):
    """Case 5: Release and settlement do not corrupt reserved_balance or other reservations."""
    monkeypatch.setattr(settings, "early_access_enabled", True)
    user = User(email="concurrent-user@ceaser.local")
    db_session.add(user)
    db_session.commit()

    service = CreditService(db_session)
    wallet = service.wallet(user.id)
    # Simulate a prior existing hold of 20 credits from another service
    wallet.reserved_balance = 20
    db_session.commit()

    # Early access reservation
    service.reserve(user.id, "req-ea-1", "ai_conversation", estimate=5)
    db_session.refresh(wallet)
    # Reserved balance must NOT be touched
    assert wallet.reserved_balance == 20

    # Release req-ea-1
    service.release(user.id, "req-ea-1")
    db_session.refresh(wallet)
    # Reserved balance must STILL be 20, not 15 or 0!
    assert wallet.reserved_balance == 20

    # Another early access reservation and settlement
    service.reserve(user.id, "req-ea-2", "ai_conversation", estimate=10)
    service.settle(user.id, "req-ea-2", actual=10, meaningful_output=True)
    db_session.refresh(wallet)
    # Reserved balance must STILL be 20!
    assert wallet.reserved_balance == 20


def test_case_6_early_access_disabled_restores_enforcement(db_session, monkeypatch):
    """Case 6: Early access disabled (CEASER_EARLY_ACCESS_ENABLED=false) restores normal enforcement."""
    monkeypatch.setattr(settings, "early_access_enabled", False)
    user = User(email="enforced-user@ceaser.local")
    db_session.add(user)
    db_session.commit()

    service = CreditService(db_session)
    wallet = service.wallet(user.id)
    wallet.monthly_balance = 10
    wallet.bonus_balance = 0
    wallet.purchased_balance = 0
    wallet.reserved_balance = 0
    db_session.commit()

    # User with 10 credits requesting 20 credits must be rejected with InsufficientCreditsError
    with pytest.raises(InsufficientCreditsError):
        service.reserve(user.id, "req-enf-fail", "agent_workflow", estimate=20)

    # User with 10 credits requesting 5 credits succeeds and reserves balance
    res = service.reserve(user.id, "req-enf-pass", "ai_conversation", estimate=5)
    assert res.status == "reserved"
    db_session.refresh(wallet)
    assert wallet.reserved_balance == 5

    # Settle deducts from balance
    service.settle(user.id, "req-enf-pass", actual=5, meaningful_output=True)
    db_session.refresh(wallet)
    assert wallet.reserved_balance == 0
    assert wallet.monthly_balance == 5  # 10 - 5 = 5

    # Ledger record created
    ledger = db_session.query(CreditLedger).filter_by(user_id=user.id, request_id="req-enf-pass").one()
    assert ledger.amount == -5
    assert ledger.balance_type == "MONTHLY"
    assert ledger.transaction_type == "usage"


def test_case_7_and_8_routes_and_rate_limiting(db_session, monkeypatch):
    """Case 7 & 8: Non-streaming route and rate limiting under early access vs normal enforcement."""
    from fastapi import HTTPException
    from app.api.ceaser import routes
    from app.schemas.ceaser import CeaserChatRequest
    from app.services.orchestrator.orchestrator import CeaserOrchestrator
    from app.services.audit_service import AuditService
    from app.services.rich_response_service import RichResponseService
    from app.core.rate_limiter import rate_limiter

    user = User(email="routes-user@ceaser.local")
    db_session.add(user)
    db_session.commit()

    service = CreditService(db_session)
    wallet = service.wallet(user.id)
    wallet.monthly_balance = 0
    wallet.bonus_balance = 0
    wallet.purchased_balance = 0
    wallet.reserved_balance = 0
    db_session.commit()

    # Mock orchestrator and rich response
    monkeypatch.setattr(CeaserOrchestrator, "handle_message", lambda *a, **kw: {"response": "Hi there"})
    monkeypatch.setattr(AuditService, "record", lambda *a, **kw: None)

    class MockRich:
        def model_dump(self, mode="json"):
            return {}

    monkeypatch.setattr(RichResponseService, "compose", lambda *a, **kw: MockRich())

    # Under Early Access: zero-credit user route succeeds
    monkeypatch.setattr(settings, "early_access_enabled", True)
    payload = CeaserChatRequest(message="Hello", request_id="req-route-zero")
    response = routes.ceaser_chat(payload, user, db_session)
    assert response["response"] == "Hi there"
    db_session.refresh(wallet)
    assert wallet.monthly_balance == 0
    assert wallet.reserved_balance == 0

    # Under Normal Enforcement: zero-credit user route raises 402 Payment Required
    monkeypatch.setattr(settings, "early_access_enabled", False)
    payload_blocked = CeaserChatRequest(message="Hello again", request_id="req-route-blocked")
    with pytest.raises(HTTPException) as exc_info:
        routes.ceaser_chat(payload_blocked, user, db_session)
    assert exc_info.value.status_code == 402

    # Rate limiting verification: rate limiter remains active and enforces limit
    rate_key = f"test-rl-{user.id}"
    for _ in range(5):
        res = rate_limiter.check(rate_key, user.id, limit=5, window_seconds=60)
        assert res.allowed is True
    blocked_check = rate_limiter.check(rate_key, user.id, limit=5, window_seconds=60)
    assert blocked_check.allowed is False


def test_configuration_change_between_reserve_and_settle(db_session, monkeypatch):
    """Configuration transitions: reservation created under EA=True, settled under EA=False (and vice versa)."""
    user = User(email="config-change@ceaser.local")
    db_session.add(user)
    db_session.commit()

    service = CreditService(db_session)
    wallet = service.wallet(user.id)
    initial_monthly = wallet.monthly_balance  # 500

    # 1. Reserve under Early Access (EA=True)
    monkeypatch.setattr(settings, "early_access_enabled", True)
    res_ea = service.reserve(user.id, "req-trans-1", "ai_conversation", estimate=5)
    db_session.refresh(wallet)
    assert wallet.reserved_balance == 0

    # Switch config to Commercial enforcement (EA=False) before settlement
    monkeypatch.setattr(settings, "early_access_enabled", False)
    service.settle(user.id, "req-trans-1", actual=5, meaningful_output=True)
    db_session.refresh(wallet)
    # Because req-trans-1 was created under early access, it must NOT deduct balance even though setting is now False!
    assert wallet.monthly_balance == initial_monthly
    assert wallet.reserved_balance == 0

    # 2. Reverse: Reserve under Commercial enforcement (EA=False)
    monkeypatch.setattr(settings, "early_access_enabled", False)
    res_comm = service.reserve(user.id, "req-trans-2", "ai_conversation", estimate=10)
    db_session.refresh(wallet)
    # Balance reserved
    assert wallet.reserved_balance == 10

    # Switch config to Early Access (EA=True) before settlement
    monkeypatch.setattr(settings, "early_access_enabled", True)
    service.settle(user.id, "req-trans-2", actual=10, meaningful_output=True)
    db_session.refresh(wallet)
    # The hold of 10 must be released properly, leaving reserved_balance at 0!
    assert wallet.reserved_balance == 0


def test_repeated_settlement_and_repeated_release(db_session, monkeypatch):
    """Verify repeated settlement and release are strictly idempotent."""
    monkeypatch.setattr(settings, "early_access_enabled", True)
    user = User(email="repeated-ops@ceaser.local")
    db_session.add(user)
    db_session.commit()

    service = CreditService(db_session)
    # Test repeated settlement
    res1 = service.reserve(user.id, "req-rep-settle", "ai_conversation", estimate=5)
    s1 = service.settle(user.id, "req-rep-settle", actual=5, meaningful_output=True)
    s2 = service.settle(user.id, "req-rep-settle", actual=5, meaningful_output=True)
    assert s1.id == res1.id and s2.id == res1.id
    assert s1.status == "settled" and s2.status == "settled"

    # Test repeated release
    res2 = service.reserve(user.id, "req-rep-rel", "ai_conversation", estimate=5)
    r1 = service.release(user.id, "req-rep-rel")
    r2 = service.release(user.id, "req-rep-rel")
    assert r1.id == res2.id and r2.id == res2.id
    assert r1.status == "released" and r2.status == "released"


def test_usage_event_idempotency_and_metadata_preservation(db_session):
    """Verify UsageLedgerService idempotency and metadata preservation across multiple start/complete calls."""
    user = User(email="usage-idempotency@ceaser.local")
    db_session.add(user)
    db_session.commit()

    service = UsageLedgerService(db_session)
    key = f"credit:{user.id}:req-idem-telem"

    # First start call with initial metadata
    e1 = service.start(
        user_id=user.id,
        request_id="req-idem-telem",
        feature="chat",
        operation="ai_conversation",
        idempotency_key=key,
        metadata={"credit_estimate": 10, "early_access": True},
    )
    assert e1.extra_metadata["credit_estimate"] == 10
    assert e1.extra_metadata["early_access"] is True

    # Second start call with empty metadata (as called by settle)
    e2 = service.start(
        user_id=user.id,
        request_id="req-idem-telem",
        feature="chat",
        operation="ai_conversation",
        idempotency_key=key,
    )
    # Must return identical event and preserve metadata
    assert e1.id == e2.id
    assert e2.extra_metadata["credit_estimate"] == 10
    assert e2.extra_metadata["early_access"] is True

    # Complete call merging final metadata
    completed = service.complete(
        e2,
        status="completed",
        metadata={"credit_charge": 0, "workload_cost": 10},
    )
    assert completed.id == e1.id
    assert completed.status == "completed"
    assert completed.extra_metadata["credit_estimate"] == 10
    assert completed.extra_metadata["early_access"] is True
    assert completed.extra_metadata["credit_charge"] == 0
    assert completed.extra_metadata["workload_cost"] == 10

    # Ensure only 1 row exists in database
    count = db_session.query(UsageLedger).filter_by(idempotency_key=key).count()
    assert count == 1


def test_streaming_route_zero_credit_under_early_access(monkeypatch):
    """Verify streaming chat route under early access for zero-credit user vs enforcement when disabled."""
    import asyncio
    from types import SimpleNamespace
    from fastapi import HTTPException
    from starlette.requests import Request
    from app.api.ceaser import routes
    from app.schemas.ceaser import CeaserChatRequest
    from app.services.orchestrator.orchestrator import CeaserOrchestrator
    from app.services.conversation_service import ConversationService
    from app.core.database.base import Base

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    with factory() as db:
        user = User(email="stream-ea@ceaser.local")
        db.add(user)
        db.commit()
        user_id = user.id
        service = CreditService(db)
        wallet = service.wallet(user_id)
        wallet.monthly_balance = 0
        wallet.bonus_balance = 0
        wallet.purchased_balance = 0
        wallet.reserved_balance = 0
        db.commit()

    monkeypatch.setattr(routes, "SessionLocal", factory)

    def fake_request():
        req = Request({"type": "http", "method": "POST", "path": "/ceaser/chat/stream", "headers": []})
        req.state.request_id = "stream-ea-test"
        return req

    # Under Early Access: zero-credit user stream initiates reservation successfully
    monkeypatch.setattr(settings, "early_access_enabled", True)
    with factory() as db:
        res = asyncio.run(
            routes.ceaser_chat_stream(
                fake_request(),
                CeaserChatRequest(message="hi", request_id="stream-zero-1"),
                SimpleNamespace(id=user_id),
                db,
            )
        )
        assert res.status_code == 200

    # Under Normal Enforcement: zero-credit user stream fails immediately with 402
    monkeypatch.setattr(settings, "early_access_enabled", False)
    with factory() as db:
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(
                routes.ceaser_chat_stream(
                    fake_request(),
                    CeaserChatRequest(message="hi again", request_id="stream-zero-2"),
                    SimpleNamespace(id=user_id),
                    db,
                )
            )
        assert exc_info.value.status_code == 402



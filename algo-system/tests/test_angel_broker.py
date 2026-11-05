import asyncio
from datetime import datetime

import pandas as pd
import pytest

from backend.brokers.angel import AngelDataError, AngelLoginError, AngelOneAdapter, AngelOrderError, INTERVAL_MAP
from backend.core.events import EventBus
from backend.core.models import OrderRequest, Side


class FakeSmartConnect:
    """Mimics enough of SmartApi.SmartConnect to test our adapter without the real SDK/network."""

    def __init__(self, login_ok=True, candle_plan=None, order_plan="ok"):
        self.login_ok = login_ok
        self.candle_plan = candle_plan or []   # list of responses to return, one per call
        self.candle_calls: list[dict] = []
        self.login_calls: list[tuple] = []
        self.order_plan = order_plan           # "ok" | "reject"
        self.order_calls: list[tuple] = []

    def generateSession(self, clientCode, password, totp):
        self.login_calls.append((clientCode, password, totp))
        if self.login_ok:
            return {"status": True, "data": {"jwtToken": "jwt-abc", "refreshToken": "refresh-abc"}}
        return {"status": False, "message": "Invalid totp", "errorcode": "AB1050"}

    def getCandleData(self, params):
        self.candle_calls.append(params)
        return self.candle_plan[len(self.candle_calls) - 1]

    def placeOrder(self, params):
        self.order_calls.append(("place", params))
        return None if self.order_plan == "reject" else "order-123"

    def modifyOrder(self, params):
        self.order_calls.append(("modify", params))
        return {"status": self.order_plan != "reject", "message": "rejected: RMS limit"}

    def cancelOrder(self, order_id, variety):
        self.order_calls.append(("cancel", {"orderid": order_id, "variety": variety}))
        return {"status": self.order_plan != "reject", "message": "rejected: order not found"}

    def position(self):
        return {"status": True, "data": [{"tradingsymbol": "RELIANCE-EQ", "netqty": "10"}]}

    def rmsLimit(self):
        return {"status": True, "data": {"net": "50000.00", "availablecash": "45000.00"}}


def make_adapter(client, totp_secret="JBSWY3DPEHPK3PXP", symbol_map=None):
    return AngelOneAdapter(EventBus(), api_key="key", client_code="C123", pin="1234",
                           totp_secret=totp_secret, client=client, symbol_map=symbol_map)


RELIANCE_MAP = {"RELIANCE": {"token": "2885", "exchange": "NSE", "tradingsymbol": "RELIANCE-EQ"}}


def test_login_success_stores_session():
    client = FakeSmartConnect(login_ok=True)
    adapter = make_adapter(client)
    session = adapter.login()
    assert session["jwtToken"] == "jwt-abc"
    assert adapter.session is session
    # a real 6-digit TOTP was generated and passed through, not a placeholder
    assert len(client.login_calls[0][2]) == 6 and client.login_calls[0][2].isdigit()
    assert client.login_calls[0][:2] == ("C123", "1234")


def test_login_failure_raises_with_message():
    client = FakeSmartConnect(login_ok=False)
    adapter = make_adapter(client)
    with pytest.raises(AngelLoginError, match="Invalid totp"):
        adapter.login()
    assert adapter.session is None


def test_get_candle_data_parses_rows_into_dataframe():
    rows = [["2023-11-20T09:15:00+05:30", "100.0", "101.5", "99.5", "100.8", "12345"],
            ["2023-11-20T09:20:00+05:30", "100.8", "102.0", "100.5", "101.9", "23456"]]
    client = FakeSmartConnect(candle_plan=[{"status": True, "data": rows}])
    adapter = make_adapter(client)
    df, err = adapter.get_candle_data({"exchange": "NSE", "token": "2885"}, "5m",
                                      datetime(2023, 11, 20), datetime(2023, 11, 21))
    assert err is None
    assert len(df) == 2
    assert df["close"].tolist() == [100.8, 101.9]
    assert pd.api.types.is_datetime64_any_dtype(df["ts"])
    assert df["ts"].iloc[0].hour == 9 and df["ts"].iloc[0].minute == 15
    assert client.candle_calls[0]["interval"] == "FIVE_MINUTE"
    assert client.candle_calls[0]["fromdate"] == "2023-11-20 00:00"


def test_get_candle_data_empty_response_returns_empty_frame_no_error():
    client = FakeSmartConnect(candle_plan=[{"status": True, "data": []}])
    adapter = make_adapter(client)
    df, err = adapter.get_candle_data({"exchange": "NSE", "token": "2885"}, "1d",
                                      datetime(2023, 11, 20), datetime(2023, 11, 21))
    assert err is None and df is not None and df.empty
    assert list(df.columns) == ["ts", "open", "high", "low", "close", "volume"]


def test_get_candle_data_error_response_returns_message_not_exception():
    client = FakeSmartConnect(candle_plan=[
        {"status": False, "message": "Access denied because of exceeding access rate", "errorcode": "AB2000"}])
    adapter = make_adapter(client)
    df, err = adapter.get_candle_data({"exchange": "NSE", "token": "2885"}, "1m",
                                      datetime(2023, 11, 20), datetime(2023, 11, 21))
    assert df is None and "exceeding access rate" in err


def test_all_our_timeframes_map_to_an_angel_interval():
    for tf in ("1m", "5m", "15m", "1h", "1d"):
        assert tf in INTERVAL_MAP


def test_get_historical_wraps_sync_call_and_raises_on_error():
    client = FakeSmartConnect(candle_plan=[{"status": False, "message": "bad token"}])
    adapter = make_adapter(client)

    async def go():
        await adapter.get_historical("RELIANCE", "1d", datetime(2023, 1, 1).date(), datetime(2023, 1, 2).date())

    with pytest.raises(AngelDataError, match="bad token"):
        asyncio.run(go())


# ---------------------------------------------------------------------- order placement
def make_order(**overrides):
    base = dict(symbol="RELIANCE", side=Side.BUY, qty=10, order_type="MARKET", product="MIS")
    base.update(overrides)
    return OrderRequest(**base)


def test_place_order_maps_fields_and_returns_order_id():
    client = FakeSmartConnect()
    adapter = make_adapter(client, symbol_map=RELIANCE_MAP)
    order_id = adapter.place_order_sync(make_order(tag="orb_v1"))
    assert order_id == "order-123"
    kind, params = client.order_calls[0]
    assert kind == "place"
    assert params["tradingsymbol"] == "RELIANCE-EQ" and params["symboltoken"] == "2885"
    assert params["transactiontype"] == "BUY" and params["ordertype"] == "MARKET"
    assert params["producttype"] == "INTRADAY" and params["variety"] == "NORMAL"
    assert params["quantity"] == "10" and params["ordertag"] == "orb_v1"


def test_place_order_sl_uses_stoploss_variety_and_ordertype():
    client = FakeSmartConnect()
    adapter = make_adapter(client, symbol_map=RELIANCE_MAP)
    adapter.place_order_sync(make_order(order_type="SL-M", trigger_price=95.0, product="CNC"))
    _, params = client.order_calls[0]
    assert params["variety"] == "STOPLOSS" and params["ordertype"] == "STOPLOSS_MARKET"
    assert params["producttype"] == "DELIVERY" and params["triggerprice"] == 95.0


def test_place_order_unknown_symbol_raises_clear_error():
    adapter = make_adapter(FakeSmartConnect(), symbol_map={})
    with pytest.raises(AngelOrderError, match="RELIANCE"):
        adapter.place_order_sync(make_order())


def test_place_order_rejected_raises():
    client = FakeSmartConnect(order_plan="reject")
    adapter = make_adapter(client, symbol_map=RELIANCE_MAP)
    with pytest.raises(AngelOrderError, match="rejected"):
        adapter.place_order_sync(make_order())


def test_modify_order_maps_changes():
    client = FakeSmartConnect()
    adapter = make_adapter(client, symbol_map=RELIANCE_MAP)
    adapter.modify_order_sync("order-123", price=101.5, qty=20)
    _, params = client.order_calls[0]
    assert params == {"orderid": "order-123", "variety": "NORMAL", "price": 101.5, "quantity": "20"}


def test_modify_order_rejected_raises():
    client = FakeSmartConnect(order_plan="reject")
    adapter = make_adapter(client, symbol_map=RELIANCE_MAP)
    with pytest.raises(AngelOrderError, match="RMS limit"):
        adapter.modify_order_sync("order-123", price=101.5)


def test_cancel_order_success_and_rejection():
    ok_client = FakeSmartConnect()
    make_adapter(ok_client).cancel_order_sync("order-123")   # no exception
    assert ok_client.order_calls[0] == ("cancel", {"orderid": "order-123", "variety": "NORMAL"})

    bad_client = FakeSmartConnect(order_plan="reject")
    with pytest.raises(AngelOrderError, match="order not found"):
        make_adapter(bad_client).cancel_order_sync("order-999")


def test_positions_and_funds_sync():
    client = FakeSmartConnect()
    adapter = make_adapter(client)
    positions = adapter.positions_sync()
    assert positions[0]["tradingsymbol"] == "RELIANCE-EQ"
    funds = adapter.funds_sync()
    assert funds["availablecash"] == "45000.00"


def test_async_order_methods_wrap_the_sync_versions():
    client = FakeSmartConnect()
    adapter = make_adapter(client, symbol_map=RELIANCE_MAP)

    async def go():
        order_id = await adapter.place_order(make_order())
        await adapter.modify_order(order_id, price=102.0)
        await adapter.cancel_order(order_id)
        return await adapter.positions(), await adapter.funds()

    positions, funds = asyncio.run(go())
    assert [k for k, _ in client.order_calls] == ["place", "modify", "cancel"]
    assert positions and funds


def test_nothing_calls_order_methods_automatically():
    """Sanity check on the module's core safety claim: creating/connecting an adapter must not place,
    modify or cancel any order by itself."""
    adapter = make_adapter(FakeSmartConnect(), symbol_map=RELIANCE_MAP)
    asyncio.run(adapter.connect())
    assert adapter._client.order_calls == []

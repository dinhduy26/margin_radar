from datetime import date, timedelta


class FakeResp:
    def __init__(self, status=200, body=None):
        self.status_code = status
        self._body = body

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


class FakeSession:

    def __init__(self, routes):
        self.routes = routes
        self.log = []
        self.token_calls = 0

    def post(self, url, json=None, timeout=None):
        self.token_calls += 1
        return FakeResp(200, {"accessToken": "T%d" % self.token_calls, "expiresAt": 10 ** 10})

    def get(self, url, params=None, headers=None, timeout=None):
        path = url.replace("https://api.ssi.com.vn", "")
        self.log.append((path, dict(params or {})))
        out = self.routes[path](dict(params or {}))
        return out if isinstance(out, FakeResp) else FakeResp(200, out)


def bdays(start, n):
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def fmt(d):
    return d.strftime("%Y/%m/%d")


class FakeMarket:

    def __init__(self, symbols=("AAA", "BBB", "CCC"), start=date(2026, 1, 5), n=40, fail=()):
        self.symbols = list(symbols)
        self.days = bdays(start, n)
        self.fail = set(fail)

    def _in(self, p, key_from="from", key_to="to"):
        f = p[key_from][:10].replace("/", "-")
        t = p[key_to][:10].replace("/", "-")
        return [d for d in self.days if f <= d.isoformat() <= t]

    def ohlc(self, p):
        if p["symbol"] in self.fail:
            return FakeResp(500, {"code": 500})
        rows = [{"symbol": p["symbol"], "tradingDate": fmt(d), "open": "10", "high": "10.5", "low": "9.5",
                 "close": str(10 + i * 0.01), "volume": "100000", "value": "1000000"}
                for i, d in enumerate(self.days) if d in self._in(p)]
        page, size = p["pageIndex"], p["pageSize"]
        return {"data": rows[(page - 1) * size: page * size]}

    def summary(self, p):
        if p["symbol"] in self.fail:
            return FakeResp(500, {"code": 500})
        rows = [{"symbol": p["symbol"], "tradingDate": fmt(d), "close": str(10 + i * 0.01), "totalMatch": "100000",
                 "totalMatchValue": "1000000000", "totalBuy": "300", "totalSell": "200", "totalForeignBuy": "10",
                 "totalForeignBuyValue": "100000", "totalForeignSell": "5", "totalForeignSellValue": "50000",
                 "remainForeignRoom": "1000", "totalForeignRoom": "5000"}
                for i, d in enumerate(self.days) if d in self._in(p)]
        page, size = p["pageIndex"], p["pageSize"]
        return {"data": rows[(page - 1) * size: page * size]}

    def board(self, p):
        rows = [{"symbol": s, "board": "HOSE", "symbolNameVi": s, "icbCode": "8300", "icbName": "Ngân hàng",
                 "listedShare": "1000000"} for s in self.symbols]
        rows.append({"symbol": "CAAA2601", "board": "HOSE", "cwUnderlyingSymbol": "AAA"})
        rows.append({"symbol": "E1VFVN30", "board": "HOSE"})
        return rows

    def index(self, p):
        d = p["tradingDate"]
        if d.replace("/", "-") not in [x.isoformat() for x in self.days]:
            return {"code": 204, "msg": "No Content"}
        return [{"tradingDate": d, "indexValue": "1200", "totalAdvanceStock": "200", "totalDeclineStock": "150",
                 "totalNoChangeStock": "50", "totalCeilingStock": "3", "totalFloorStock": "2", "totalMatchValue": "2e13"}]

    def master(self, p):
        return {"data": [{"symbol": s, "tradingDate": fmt(self.days[-1]), "refPrice": "10000", "ceiling": "10700",
                          "floor": "9300"} for s in self.symbols]} if p["pageIndex"] == 1 else {"data": []}

    def corp(self, p):
        f, t = p["from"].replace("/", "-"), p["to"].replace("/", "-")
        ev = [{"symbol": "AAA", "eventTitle": "Trả cổ tức năm 2025 bằng tiền, 1.000 đồng/CP", "exrightDate": fmt(self.days[-1] + timedelta(days=7)),
               "recordDate": fmt(self.days[-1] + timedelta(days=8)), "issueDate": "", "exchange": "HOSE", "ratio": "0.95"},
              {"symbol": "BBB", "eventTitle": "Đại hội đồng cổ đông thường niên năm 2026", "exrightDate": fmt(self.days[-1] - timedelta(days=3)),
               "recordDate": "", "issueDate": "", "exchange": "HOSE", "ratio": ""},
              {"symbol": "ZZZ", "eventTitle": "Thưởng cổ phiếu, tỷ lệ 100:10", "exrightDate": fmt(self.days[-1] + timedelta(days=5)),
               "recordDate": "", "issueDate": "", "exchange": "HNX", "ratio": "0.909"}]
        rows = [e for e in ev if f <= e["exrightDate"].replace("/", "-") <= t]
        page, size = p["pageIndex"], p["pageSize"]
        return {"data": rows[(page - 1) * size: page * size]}

    def routes(self):
        return {"/api/v3/data/corporateActions": self.corp, "/api/v3/data/ohlc": self.ohlc, "/api/v3/data/securitiesSummary": self.summary,
                "/api/v3/data/securitiesByBoard": self.board, "/api/v3/data/indexSummary": self.index,
                "/api/v3/data/masterdata": self.master}

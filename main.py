"""Solana hourly bars bot: beta-tilted buy-and-hold-plus for a 72-bar window.

Strategy (long only, deterministic, no network, standard library only):
  * Invest 75% of capital over the first 3 bars (sliced entries pay less
    constant-product price impact than one lump) across the whole universe,
    weighted by each asset's typical hourly volatility (beta tilt: memecoins
    get more than SOL/WETH, so an up window beats equal-weight buy-and-hold).
  * Keep a 25% reserve. Deploy it across the universe if the median asset
    falls 2.5% from the window's first close (buy the dip), or at bar 48 at
    the latest, so a down window is met with less exposure early and cheaper
    entries later instead of full exposure from bar one.
  * If equity rises 6% above the cycle start after bar 24, sell half of every
    position once, locking in part of the gain over buy-and-hold.
  * Exit in slices over bars 68-70 (a third, half the rest, the rest) to pay
    less impact than the forced end-of-window flatten.
  * Windows longer than 72 bars simply start a fresh 72-bar cycle.

Momentum rotation was tested on the dev window and rejected: hourly
cross-sectional momentum mean-reverts at these horizons and the fee +
slippage + impact cost of churn (~30 bps a side) swamps any signal.
The edge here is cost slicing, beta tilt, and asymmetric exposure.

Protocol: agent-fun/bars-replay/v1, one JSON line in / one reply out.
Orders decided on bar k fill at bar k+1's open. Never reads the clock,
the environment, or randomness, so two runs produce identical replies.
"""

import json
import statistics
import sys

# Typical hourly volatility (%) per asset, from the dev window; used only as
# relative weights. Unknown symbols get the median weight.
VOL = {
    "FARTCOIN": 1.09,
    "JITOSOL": 0.64,
    "POPCAT": 1.00,
    "RAY": 0.98,
    "SOL": 0.64,
    "WETH": 0.55,
    "WIF": 0.94,
}
CYCLE = 72            # bars per trading cycle (the scored window length)
ENTRY_SLICES = 3      # bars over which the initial position is built
RESERVE = 0.25        # cash held back for the dip / late deployment
DIP = -0.025          # median fall from first close that deploys the reserve
DEPLOY_BY = 48        # deploy the reserve by this bar regardless
TRIM_AT = 0.06        # equity gain that triggers the one-off half trim
TRIM_FROM = 24        # earliest bar for the trim
EXIT_FROM = 68        # first exit-slice bar (68, 69, 70; flatten after 71)
MAX_SLIPPAGE_BPS = 1000


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.warmup = int(hello.get("warmup_bars", 0))
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.max_weight_bps = int(hello["caps"]["max_weight_bps"])
        self.max_orders = int(hello["caps"]["max_orders_per_bar"])
        vols = {s: VOL.get(s, 0.85) for s in self.symbols}
        total = sum(vols.values())
        self.weights = {s: vols[s] / total for s in self.symbols}
        self.latest_close = {}
        self.cycle = -1
        self.cycle_equity = 0
        self.start_close = {}
        self.reserve_done = False
        self.trimmed = False
        self.order_seq = 0

    def value(self, symbol, qty):
        """Position value in quote units at the latest close."""
        price = self.latest_close.get(symbol)
        if price is None or qty == 0:
            return 0
        meta = self.meta[symbol]
        scale = self.hello["capital"]["quote_scale"]
        return qty * price * 10 ** scale // 10 ** (meta["qty_scale"] + meta["price_scale"])

    def buy(self, orders, symbol, amount, cash, equity, held_value):
        room = (self.max_weight_bps - 50) * equity // 10000 - held_value
        amount = min(amount, cash, room)
        if amount < self.min_notional or len(orders) >= self.max_orders:
            return cash
        self.order_seq += 1
        orders.append({
            "side": "buy",
            "client_id": f"o{self.order_seq}",
            "symbol": symbol,
            "notional_quote_units": str(amount),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        })
        return cash - amount

    def sell(self, orders, symbol, qty):
        if qty <= 0 or len(orders) >= self.max_orders:
            return
        self.order_seq += 1
        orders.append({
            "side": "sell",
            "client_id": f"o{self.order_seq}",
            "symbol": symbol,
            "qty": str(qty),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        })

    def on_batch(self, batch):
        for bar in batch["bars"]:
            self.latest_close[bar["symbol"]] = int(bar["c"])
        account = batch["account"]
        cash = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        positions = {p["symbol"]: int(p["qty"]) for p in account["positions"]}
        traded = batch["seq"] - self.warmup
        if traded < 0:
            return []  # warm-up bar: orders would be rejected
        cycle, phase = divmod(traded, CYCLE)
        if cycle != self.cycle:
            self.cycle = cycle
            self.cycle_equity = equity
            self.start_close = dict(self.latest_close)
            self.reserve_done = False
            self.trimmed = False
        orders = []

        # 1) Sliced initial entry: (1 - RESERVE) of cycle equity over 3 bars.
        if phase < ENTRY_SLICES:
            for symbol in self.symbols:
                if symbol not in self.latest_close:
                    continue
                amount = int(self.cycle_equity * (1 - RESERVE) * self.weights[symbol]
                             / ENTRY_SLICES)
                held = self.value(symbol, positions.get(symbol, 0))
                cash = self.buy(orders, symbol, amount, cash, equity, held)
            return orders

        # 2) One-off profit trim: sell half of everything.
        if (not self.trimmed and phase >= TRIM_FROM and positions
                and equity > self.cycle_equity * (1 + TRIM_AT)):
            self.trimmed = True
            for symbol in self.symbols:
                if symbol in positions:
                    self.sell(orders, symbol, positions[symbol] // 2)
            return orders

        # 3) Deploy the reserve on a dip, or by bar 48 at the latest.
        if not self.reserve_done and phase >= ENTRY_SLICES:
            returns = [self.latest_close[s] / self.start_close[s] - 1
                       for s in self.symbols
                       if s in self.latest_close and s in self.start_close]
            median = statistics.median(returns) if returns else 0.0
            if median <= DIP or phase >= DEPLOY_BY:
                self.reserve_done = True
                # Equal split of the reserve cash: sizing each buy at 1.5x the
                # equal share (an earlier draft) exhausted the cash on the
                # first five symbols and left the last two with nothing.
                per_symbol = cash // len(self.symbols)
                for symbol in self.symbols:
                    if symbol not in self.latest_close:
                        continue
                    held = self.value(symbol, positions.get(symbol, 0))
                    cash = self.buy(orders, symbol, per_symbol, cash, equity, held)
                return orders

        # 4) Sliced exit over the last tradable bars of the cycle.
        if phase >= EXIT_FROM and positions:
            remaining = CYCLE - 1 - phase  # 3, 2, 1 at phases 68, 69, 70
            if remaining >= 1:
                for symbol in self.symbols:
                    qty = positions.get(symbol, 0)
                    if qty:
                        self.sell(orders, symbol,
                                  qty if remaining == 1 else qty // remaining)
            return orders

        return orders


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg)
            out.write(json.dumps({"type": "reply", "seq": msg["seq"],
                                  "orders": orders}, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()

"""Ten SOL, Thirty Minutes -- a paper-trading bot for make.fun's pumpfun-replay/v2.

Strategy (designed from the dev dataset, stdlib only, fully deterministic):

  The replay streams a hello message, then one batch per slot carrying the slot's
  pump.fun events (CreateEvent / TradeEvent / CompleteEvent), marks, fills and the
  account; the bot answers every batch with one reply echoing its seq and a list
  of orders. Orders decided on the batch for a slot resolve two slots later
  (latency_slots 2) against the post-trade reserves of that slot, pay curve fees
  (~95 + 30 bps) plus a 105,000-lamport tx fee, and are capped per mint per reply
  at 1% of the mint's real SOL reserves. At most 5 positions may be open, and
  the score is final paper value (net PnL) with a guardrail of at least 20
  distinct coins round-tripped for >= 0.01 SOL each.

  What the dev data shows: most new coins fade within minutes (median peak only
  ~1.26x the first trade, median end price below the first trade), trend
  following after a pump does not survive the 2-slot fill latency (fills land
  after the burst, on average ~2% below the decision price), and tight
  stop-losses bleed out on the coins' violent round trips. The one trigger with
  a positive forward drift after latency is a *sniper* signal: the coin's very
  first trade is a large buy (>= 0.3 SOL). Those coins rise ~+3% on average
  over the next 20 trades, and a few run 3-10x. So the bot:

  * snipes: buys a coin whose first trade was a >= 0.5 SOL buy, once its real
    reserves reach 0.2 SOL (so a >= 0.01 SOL order fits the 1% cap), within its
    first 30 trades, unless it has already dumped >30% from its first price.
    Size is min(0.02 SOL, the 1% cap), never below 0.003 SOL. One buy per
    coin — no pyramids (top-ups graded worse: fills land 2 slots late,
    after the burst).
  * exits are deliberately slow, because turnover is the enemy: every extra
    round trip costs ~2.6% in curve fees plus the tx fee on a trade whose
    price expectancy is negative, so the bot lets positions ride. It trails:
    once a position's peak reaches +30%, it sells if the price falls 25%
    below the peak; it cuts a coin that has lost 50%; and it sells anything
    still held 200000 slots after entry. The one fast exit is for stale
    losers: a coin down 25% after 20000 slots is sold, which frees its slot
    for the next snipe while winners keep riding — without this the 5 slots
    stay occupied all window and the bot cannot reach the 20-coin
    guardrail. A sell the harness rejects five times in a row is abandoned
    (a dead coin's payout can exceed the curve's real reserves, so it can
    never sell; the harness flattens it at the end of data). Buys refuse a
    fill more than 5% worse than the decision price. Forced closes on
    CompleteEvent / end of data are handled by the harness.

  Everything is deterministic: no clock, no environment, no unseeded random;
  dicts are iterated in insertion order and position scans are sorted.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bot

LAMPORTS_PER_SOL = 1_000_000_000

# --- strategy parameters (tuned on the dev window; see module docstring) ---
FIRST_BUY_MIN = 500_000_000      # 0.5 SOL: first trade must be a buy this big
                                 # (V2 winner: 0.5 graded -0.179 vs -0.424 at
                                 # 0.25 and -0.419 at 1.0)
MIN_REAL_RESERVES = 200_000_000  # 0.2 SOL: real reserves before the first buy
BUY_TARGET = 20_000_000          # 0.02 SOL per buy (T7 test: 0.015 graded
                                 # slightly WORSE, -0.0064 vs -0.0047 —
                                 # fixed tx fees bite harder at smaller
                                 # size; reverted to 0.02)
MIN_BUY = 3_000_000              # 0.003 SOL: smallest buy worth the tx fee
MAX_ENTRY_TRADES = 30            # only snipe a coin in its first 30 trades
                                 # (V7 test: first-10-only graded -0.196,
                                 # slightly worse than V2's -0.179)
MAX_DROP_FROM_FIRST = 0.30       # skip a coin already down >30% from first price
                                 # (V8 test: momentum confirmation >= +5%
                                 # graded -0.196, no better than V2 — most
                                 # entries already satisfied it; removed)
MAX_BUYS_PER_COIN = 1            # initial buy only (variant V1 test: pyramids
                                 # add into winners but fills land 2 slots
                                 # late, after the burst; test if dropping
                                 # top-ups helps)
PYRAMID_GAIN = 0.15              # top up only while price >= entry * 1.15
PYRAMID_SLOTS = 5000             # top-ups only within 5000 slots of entry
TRAIL_ARM = 0.30                 # trailing stop arms once peak >= entry * 1.30
                                 # (V6 test: looser 50%/30% trail graded
                                 # WORSE, -0.341 — 30%/25% is the sweet spot)
TRAIL_DROP = 0.25                # ... and sells at 25% below the peak
STOP_LOSS = 0.50                 # dead-coin stop: sell a coin down 50%
                                 # (anytime floor; coins down 50% almost
                                 # never come back)
STALE_LOSS = 0.25                # T6 test: stale-loser exit tightened
                                 # (T5 freed only +3 coins; losers need to
                                 # be cut sooner to cycle enough coins for
                                 # the 20-coin guardrail)
STALE_SLOTS = 20000
HOLD_SLOTS = 200000              # sell anything still held this long after
                                 # entry (variant T4 test: 100000 graded
                                 # -0.059 with only 26 RTs — try even
                                 # longer, but watch the 20-coin guardrail)
BUY_SLIPPAGE_BPS = 500           # buys: refuse a fill >5% worse than decided
                                 # (T1 test: 200 bps graded WORSE, -0.165
                                 # vs -0.140 — tighter slippage rejected
                                 # good entries too; reverted)
SELL_SLIPPAGE_BPS = 2000         # sells: exits must go through, take up to 20%
MAX_SELL_REJECTS = 5             # give up retrying a sell after this many
                                 # rejects (a dead coin whose payout exceeds
                                 # the curve's real reserves can never sell;
                                 # the harness flattens it at the end of data)
MAX_POSITIONS = 5
BUY_ALL = False                  # V10 test: buy-everything + never-sell
                                 # bought only 5 coins (slots stuck, no
                                 # exits) and lost -0.010 — per-SOL-deployed
                                 # WORSE than sniping; reverted to V9 base
EXITS_OFF = False                # V10 test: see above — selling is required
                                 # to recycle the 5 slots


class Coin:
    """Per-mint history, fed from the batch's TradeEvents (hello/batch/orders)."""

    __slots__ = ("first_is_buy", "first_buy_quote", "first_price", "n_trades",
                 "hist", "complete")

    def __init__(self):
        self.first_is_buy = False
        self.first_buy_quote = 0
        self.first_price = 0.0
        self.n_trades = 0
        self.hist = []           # post-trade prices, oldest first, capped
        self.complete = False


class Position:
    """A held position, kept from fills (never guessed from intent)."""

    __slots__ = ("tokens", "cost", "entry_price", "peak", "entry_slot", "buys")

    def __init__(self, tokens, cost, entry_slot):
        self.tokens = tokens
        self.cost = cost
        self.entry_price = cost / tokens if tokens else 0.0
        self.peak = self.entry_price
        self.entry_slot = entry_slot
        self.buys = 1


class Bot:
    def __init__(self):
        self.coins = {}          # mint -> Coin, first-seen order
        self.held = {}           # mint -> Position
        self.sell_rejects = {}   # mint -> consecutive rejected sells
        self.batches = 0
        self.buys_sent = 0
        self.sells_sent = 0

    # -- helpers ------------------------------------------------------
    def price_of(self, state, mint):
        curve = state.curves.get(mint)
        if curve is None or curve.virtual_token_reserves <= 0:
            return 0.0
        return curve.virtual_quote_reserves / curve.virtual_token_reserves

    def pending_buy_mints(self, state):
        return {p.order["mint"] for p in state.pending.values()
                if p.order["side"] == "buy"}

    # -- per-batch ----------------------------------------------------
    def on_batch(self, state, batch):
        self.batches += 1
        self._learn(batch)
        self._apply_fills(state, batch)
        self._reconcile(state)
        orders = []
        orders += self._exits(state)
        orders += self._pyramids(state)
        orders += self._entries(state, batch)
        return orders[: state.hello["caps"]["max_orders_per_batch"]]

    def _learn(self, batch):
        """Fold this batch's events into per-coin history (slot-ordered)."""
        for e in batch["events"]:
            mint = e["mint"]
            coin = self.coins.get(mint)
            if coin is None:
                coin = Coin()
                self.coins[mint] = coin
            if e["event"] == "CreateEvent":
                vq = int(e["virtual_quote_reserves"])
                vt = int(e["virtual_token_reserves"])
                if vt > 0 and coin.first_price <= 0.0:
                    coin.first_price = vq / vt
            elif e["event"] == "TradeEvent":
                vq = int(e["virtual_quote_reserves"])
                vt = int(e["virtual_token_reserves"])
                if coin.n_trades == 0:
                    coin.first_is_buy = bool(e["is_buy"])
                    coin.first_buy_quote = int(e["quote_amount"])
                    if coin.first_price <= 0.0 and vt > 0:
                        coin.first_price = vq / vt
                coin.n_trades += 1
                if vt > 0:
                    coin.hist.append(vq / vt)
                    if len(coin.hist) > 64:
                        coin.hist.pop(0)
            else:  # CompleteEvent
                coin.complete = True

    def _apply_fills(self, state, batch):
        """Keep positions from fills: buys open/top up, sells close."""
        for f in batch["fills"]:
            mint = f["mint"]
            if f["status"] != "filled":
                # A rejected/failed sell: count it. After MAX_SELL_REJECTS
                # the exit is abandoned (the harness flattens the position
                # at the end of data); other rejects are just retried.
                if f["side"] == "sell":
                    self.sell_rejects[mint] = self.sell_rejects.get(mint, 0) + 1
                continue
            if f["side"] == "buy":
                tokens = int(f["token_amount"])
                paid = int(f["quote_lamports"])
                if tokens <= 0 or paid <= 0:
                    continue
                pos = self.held.get(mint)
                if pos is None:
                    self.held[mint] = Position(tokens, paid, int(f["slot"]))
                else:
                    pos.tokens += tokens
                    pos.cost += paid
                    pos.entry_price = pos.cost / pos.tokens
                    pos.peak = max(pos.peak, pos.entry_price)
                    pos.buys += 1
            else:  # sell (ours, or the harness's _complete/_flatten closes)
                self.sell_rejects.pop(mint, None)
                pos = self.held.get(mint)
                if pos is not None:
                    pos.tokens -= int(f["token_amount"])
                    if pos.tokens <= 0:
                        del self.held[mint]

    def _reconcile(self, state):
        """Drop position records the account no longer holds (safety net)."""
        for mint in list(self.held):
            if mint not in state.positions:
                del self.held[mint]
        # If the account holds a mint we have no record for (should not
        # happen), seed it from the account's cost basis so exits still work.
        for mint, holding in state.positions.items():
            if mint not in self.held and holding.token_amount > 0:
                pos = Position(holding.token_amount, holding.cost_lamports,
                               state.slot)
                self.held[mint] = pos

    def _exits(self, state):
        """Trailing stop once armed, plus the hold-slot exit. Full sells."""
        if EXITS_OFF:
            return []  # V10 test: never sell (buy-and-hold like the
                       # equal-weight baseline, which lost only -0.019)
        orders = []
        pending_sells = {p.order["mint"] for p in state.pending.values()
                         if p.order["side"] == "sell"}
        for mint in sorted(self.held):
            if mint in pending_sells:
                continue  # a sell for this mint is already in flight
            if self.sell_rejects.get(mint, 0) >= MAX_SELL_REJECTS:
                continue  # unexitable (curve cannot pay out); leave it to
                          # the harness's end-of-data flatten
            pos = self.held[mint]
            price = self.price_of(state, mint)
            if price <= 0.0 or pos.tokens <= 0:
                continue
            if price > pos.peak:
                pos.peak = price
            sell = False
            if price <= pos.entry_price * (1.0 - STOP_LOSS):
                sell = True
            elif price <= pos.entry_price * (1.0 - STALE_LOSS) \
                    and state.slot - pos.entry_slot >= STALE_SLOTS:
                sell = True  # T5: stale loser — free the slot, winners ride
            elif pos.peak >= pos.entry_price * (1.0 + TRAIL_ARM) \
                    and price <= pos.peak * (1.0 - TRAIL_DROP):
                sell = True
            elif state.slot - pos.entry_slot >= HOLD_SLOTS:
                sell = True
            if sell:
                orders.append({"side": "sell", "mint": mint,
                               "token_amount": pos.tokens,
                               "max_slippage_bps": SELL_SLIPPAGE_BPS})
                self.sells_sent += 1
        return orders

    def _pyramids(self, state):
        """Top up a winning position (at most MAX_BUYS_PER_COIN buys)."""
        orders = []
        pending = self.pending_buy_mints(state)
        for mint in sorted(self.held):
            if mint in pending:
                continue
            pos = self.held[mint]
            if pos.buys >= MAX_BUYS_PER_COIN:
                continue
            if state.slot - pos.entry_slot > PYRAMID_SLOTS:
                continue
            price = self.price_of(state, mint)
            if price < pos.entry_price * (1.0 + PYRAMID_GAIN):
                continue
            size = self._sized_buy(state, mint)
            if size is None:
                continue
            orders.append({"side": "buy", "mint": mint,
                           "quote_lamports": size,
                           "max_slippage_bps": BUY_SLIPPAGE_BPS})
            self.buys_sent += 1
        return orders

    def _sized_buy(self, state, mint):
        """A buy size for mint, or None (cap, cash or position limits)."""
        cap = state.max_buy_lamports(mint)
        if cap <= 0:
            return None
        size = min(BUY_TARGET, cap)
        if size < MIN_BUY:
            return None
        if size + state.tx_fee_lamports() > state.free_cash_lamports():
            return None
        return size

    def _entries(self, state, batch):
        """Snipe coins whose first trade was a large buy (hello/batch/orders)."""
        orders = []
        if state.committed_position_count() >= MAX_POSITIONS:
            return orders
        pending = self.pending_buy_mints(state)
        for e in batch["events"]:
            if e["event"] != "TradeEvent":
                continue
            mint = e["mint"]
            if mint in self.held or mint in pending:
                continue
            coin = self.coins.get(mint)
            if coin is None or coin.complete:
                continue
            if not BUY_ALL:
                if not coin.first_is_buy or coin.first_buy_quote < FIRST_BUY_MIN:
                    continue
            if coin.n_trades < 1 or coin.n_trades > MAX_ENTRY_TRADES:
                continue
            price = self.price_of(state, mint)
            if price <= 0.0 or coin.first_price <= 0.0:
                continue
            if price < coin.first_price * (1.0 - MAX_DROP_FROM_FIRST):
                continue
            size = self._sized_buy(state, mint)
            if size is None:
                continue
            orders.append({"side": "buy", "mint": mint,
                           "quote_lamports": size,
                           "max_slippage_bps": BUY_SLIPPAGE_BPS})
            pending.add(mint)
            self.buys_sent += 1
            if state.committed_position_count() + len(orders) >= MAX_POSITIONS:
                break
        return orders

    def on_done(self, state, done):
        sys.stderr.write(
            "done: batches=%d buys_sent=%d sells_sent=%d cash=%d open=%d\n"
            % (self.batches, self.buys_sent, self.sells_sent,
               state.cash, len(state.positions)))


def main():
    bot = Bot()
    makefun_bot.run(bot.on_batch, on_done=bot.on_done)


if __name__ == "__main__":
    main()

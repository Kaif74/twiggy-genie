import React, { useState, useEffect, useRef, useId, useLayoutEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  ArrowUp,
  ArrowUpRight,
  Check,
  ChevronDown,
  ChevronRight,
  Clock3,
  Copy,
  History,
  MapPin,
  Mic,
  Minus,
  Plus,
  Settings2,
  ShoppingBag,
  SlidersHorizontal,
  Users,
  Volume2,
  X,
  LogOut,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
  Search,
  Trash2,
  Utensils,
  AudioLines,
  MessageCircle,
  Leaf,
  LoaderCircle,
  Link2,
} from "lucide-react";
import { Bag, Genie, Plate } from "./Art";
import "./style.css";

type Profile = {
  city: string;
  diet: string;
  allergens: string[];
  address: string;
  budget: number;
  lat?: number | null;
  lng?: number | null;
};
type User = {
  name: string;
  id: string;
  demo: boolean;
  profile: Profile;
  preferences: { enabled?: boolean; spice?: string; cuisine?: string };
};
type Dish = {
  id: string;
  name: string;
  price: number;
  allergens: string[];
  veg_type: string;
  jain_friendly: boolean;
  eta_minutes: number;
  spice_level: number;
  restaurant: string;
  why?: string[];
};
type Line = {
  name: string;
  line_id: string;
  quantity: number;
  subtotal: number;
  mine: boolean;
  contributor: string;
  shared: boolean;
  veg_type: string;
};
type Basket = {
  items: Line[];
  budget: number;
  order_limit?: number | null;
  owner_saved_budget?: number | null;
  total: number;
  eta_minutes: number;
  revision: number;
  restaurant: string;
  group: boolean;
  host: boolean;
  cart_id: string;
  blockers: string[];
  members: string[];
  closed: boolean;
};
type BudgetRead = {
  owner: string;
  scope: string;
  cartId: string;
  status: "loading" | "ready" | "unavailable";
  basket?: Basket;
};
type ProfileRead = {
  owner: string;
  scope: string;
  status: "loading" | "ready" | "unavailable";
  profile?: User;
};
type Order = {
  order_id: string;
  status: string;
  can_cancel: boolean;
  restaurant: string;
  total: number;
  items: Line[];
  created: number;
};
type Trace = { name: string; ms: number; code: string };
const fallbackText: Record<string, string> = {
  daily: "Daily AI limit reached for this demo. Resets at midnight UTC",
  user_daily: "You've reached your daily AI limit. Resets at midnight UTC",
  user_minute: "Too many AI requests. Try again in a minute",
  quota_check: "Couldn't check the AI limit. Try again shortly",
  timeout: "DeepSeek timed out. Try again shortly",
  configuration: "AI isn't configured",
  provider: "DeepSeek request failed. Try again shortly",
};
type ResultSet = { id: string; expires: number; cart_revision: number };
type ChatSelection = { dish_id: string; result_set_id: string | null; shared: boolean };
type Chat = {
  text: string;
  kind?: string;
  mine?: boolean;
  options?: Dish[];
  result_set?: ResultSet;
  turnId?: string;
  cart?: Basket;
  trace?: Trace[];
  order?: Order;
  total?: number;
  weather?: string;
  usage?: { live?: boolean; reason?: string };
};
type Group = { cart_id: string; host: string };
const cities = ["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Mumbai", "Pune"];
const diets: Record<string, string> = {
  veg: "Vegetarian",
  jain: "Jain",
  eggetarian: "Eggetarian",
  nonveg: "Non-vegetarian",
};
const allergens = [
  "dairy",
  "egg",
  "gluten",
  "peanut",
  "shellfish",
  "soy",
  "tree_nut",
];
const starts = [
  ["Quick bites", "Ready in 30 min", "Show me a meal within 30 minutes"],
  ["Spice it up", "Something fiery", "Something spicy under ₹300"],
  ["Light & fresh", "Feel-good meals", "Show me a light vegetarian salad"],
  ["Under ₹250", "Pocket-friendly picks", "Show me dishes under ₹250"],
];
const statuses = [
  "PLACED",
  "ACCEPTED",
  "PREPARING",
  "OUT_FOR_DELIVERY",
  "DELIVERED",
];
const pretty = (v: string) => v.toLowerCase().replaceAll("_", " ");
// A rendered document never switches its account ID in place. Replacing the
// document clears all previous account state, including pending forms, chat,
// group membership, orders and streaming callbacks.
let currentAccountId: string | undefined;
let accountTransitioning = false;
const ACCOUNT_SIGNAL = "twiggy-account-change";
const ACCOUNT_INVALIDATED = "twiggy-account-invalidated";
class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code?: string,
  ) {
    super(message);
  }
}
function invalidateAccount() {
  if (accountTransitioning) return;
  accountTransitioning = true;
  window.dispatchEvent(new Event(ACCOUNT_INVALIDATED));
}
function publishAccountChange() {
  // Only signal that a cookie changed. Never transmit profile data or credentials.
  try {
    localStorage.setItem(ACCOUNT_SIGNAL, crypto.randomUUID());
  } catch {
    // Some browsers disable storage; focus revalidation is a fallback.
  }
  try {
    const channel = new BroadcastChannel(ACCOUNT_SIGNAL);
    channel.postMessage("changed");
    channel.close();
  } catch {
    // BroadcastChannel is not available on all browsers.
  }
  invalidateAccount();
}
function accountHeaders(unbound = false): Record<string, string> {
  if (accountTransitioning) throw Error("Your account is changing.");
  if (unbound) return {};
  if (!currentAccountId) throw Error("Your account is still loading.");
  return { "X-Twiggy-User": currentAccountId };
}
async function api(
  path: string,
  body?: unknown,
  method = body ? "POST" : "GET",
  unbound = false,
) {
  const headers = accountHeaders(unbound);
  const r = await fetch("/api/" + path, {
    method,
    headers: { "Content-Type": "application/json", ...headers },
    body: body ? JSON.stringify(body) : undefined,
  });
  const x = await r.json();
  if (accountTransitioning) throw Error("Your account is changing.");
  if (!r.ok || x.ok === false) {
    if (
      headers["X-Twiggy-User"] &&
      (x.code === "UNAUTHORIZED" || x.code === "ACCOUNT_CHANGED")
    )
      invalidateAccount();
    throw new ApiError(
      x.message || "Unable to complete that request.",
      r.status,
      x.code,
    );
  }
  return x;
}
function IconBtn({
  title,
  children,
  onClick,
  cls = "",
  disabled = false,
  expanded,
  controls,
  buttonRef,
}: {
  title: string;
  children: React.ReactNode;
  onClick: React.MouseEventHandler<HTMLButtonElement>;
  cls?: string;
  disabled?: boolean;
  expanded?: boolean;
  controls?: string;
  buttonRef?: React.Ref<HTMLButtonElement>;
}) {
  return (
    <button
      ref={buttonRef}
      className={"icon " + cls}
      aria-label={title}
      aria-expanded={expanded}
      aria-controls={controls}
      title={title}
      disabled={disabled}
      onClick={onClick}
    >
      {children}
    </button>
  );
}
function Modal({
  title,
  close,
  children,
  notice,
}: {
  title: string;
  close: () => void;
  children: React.ReactNode;
  notice?: string;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const headingId = useId();
  useLayoutEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    dialog.showModal();
    return () => {
      if (dialog.open) dialog.close();
    };
  }, []);
  return (
    <dialog
      ref={ref}
      aria-labelledby={headingId}
      onCancel={(e) => {
        e.preventDefault();
        close();
      }}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <div className="sheet">
        <div className="flex items-center justify-between mb-5">
          <h2 id={headingId}>{title}</h2>
          <IconBtn title="Close" onClick={close}>
            <X />
          </IconBtn>
        </div>
        {notice && (
          <p className="dialog-notice" role="alert">
            {notice}
          </p>
        )}
        {children}
      </div>
    </dialog>
  );
}
function ProfileEditor({
  user,
  save,
  auth = false,
}: {
  user: User;
  save: (u: User) => void;
  auth?: boolean;
}) {
  const [profile, set] = useState<Profile>(user.profile);
  // A guest may save a real display name without signing up. Only the
  // registration form should start with an empty name for a guest.
  const [name, setName] = useState(auth && user.demo ? "" : user.name);
  const [signup, sign] = useState(true);
  const [prefs, update] = useState(user.preferences);
  const [error, fail] = useState("");
  const [busy, spin] = useState(false);
  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const data = Object.fromEntries(new FormData(e.currentTarget));
    spin(true);
    try {
      save(
        auth
          ? await api(
              "auth/" + (signup ? "signup" : "login"),
              signup ? { ...data, name, profile } : data,
            )
          : await api(
              "me",
              { name: name || user.name, profile, preferences: prefs },
              "PATCH",
            ),
      );
    } catch (e) {
      fail(String(e));
    } finally {
      spin(false);
    }
  }
  return (
    <form onSubmit={submit} className="form">
      {auth && (
        <>
          <div className="switch">
            <button
              type="button"
              className={signup ? "on" : ""}
              onClick={() => sign(true)}
            >
              Create account
            </button>
            <button
              type="button"
              className={!signup ? "on" : ""}
              onClick={() => sign(false)}
            >
              Log in
            </button>
          </div>
          <label>
            Email
            <input name="email" type="email" autoComplete="email" required />
          </label>
          <label>
            Password
            <input
              name="password"
              type="password"
              autoComplete={signup ? "new-password" : "current-password"}
              required
              minLength={8}
              placeholder="At least 8 characters"
            />
          </label>
        </>
      )}
      {(!auth || signup) && (
        <>
          <label>
            Name
            <input
              required={auth}
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Your name"
            />
          </label>
          <div className="grid grid-cols-2 gap-3">
            <label>
              City
              <select
                value={profile.city}
                onChange={(e) =>
                  set({
                    ...profile,
                    city: e.target.value,
                    lat: null,
                    lng: null,
                  })
                }
              >
                {cities.map((c) => (
                  <option key={c}>{c}</option>
                ))}
              </select>
            </label>
            <label>
              Saved budget (₹)
              <input
                min={0}
                max={1000000}
                required
                type="number"
                value={profile.budget}
                onChange={(e) =>
                  set({ ...profile, budget: Number(e.target.value) })
                }
              />
            </label>
          </div>
          <small>
            Saved budget is your usual spending preference. Changing it does not
            remove an explicit order cap.
          </small>
          <label>
            Delivery address
            <input
              value={profile.address}
              onChange={(e) =>
                set({
                  ...profile,
                  address: e.target.value,
                  lat: null,
                  lng: null,
                })
              }
              placeholder="Use a sample address for this demo"
            />
          </label>
          <details>
            <summary>Delivery coordinates · optional</summary>
            <div className="grid grid-cols-2 gap-3">
              {(["lat", "lng"] as const).map((k) => (
                <label key={k}>
                  {k === "lat" ? "Latitude" : "Longitude"}
                  <input
                    type="number"
                    step="any"
                    value={profile[k] ?? ""}
                    onChange={(e) =>
                      set({
                        ...profile,
                        [k]:
                          e.target.value === "" ? null : Number(e.target.value),
                      })
                    }
                  />
                </label>
              ))}
            </div>
            <small>Otherwise we estimate travel from the city centre.</small>
          </details>
          <label>
            Diet
            <select
              value={profile.diet}
              onChange={(e) => set({ ...profile, diet: e.target.value })}
            >
              {Object.entries(diets).map(([v, l]) => (
                <option key={v} value={v}>
                  {l}
                </option>
              ))}
            </select>
          </label>
          <fieldset>
            <legend>Allergens to avoid</legend>
            <div className="chips">
              {allergens.map((a) => (
                <button
                  type="button"
                  key={a}
                  aria-pressed={profile.allergens.includes(a)}
                  className={profile.allergens.includes(a) ? "picked" : ""}
                  onClick={() =>
                    set({
                      ...profile,
                      allergens: profile.allergens.includes(a)
                        ? profile.allergens.filter((x) => x !== a)
                        : [...profile.allergens, a],
                    })
                  }
                >
                  {profile.allergens.includes(a) && <Check size={13} />}
                  {pretty(a)}
                </button>
              ))}
            </div>
          </fieldset>
          {!auth && (
            <>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={prefs.enabled !== false}
                  onChange={(e) =>
                    update({ ...prefs, enabled: e.target.checked })
                  }
                />
                Remember my favourites
              </label>
              {prefs.enabled !== false && (
                <div className="grid grid-cols-2 gap-3">
                  <label>
                    Spice
                    <select
                      value={prefs.spice || "any"}
                      onChange={(e) =>
                        update({ ...prefs, spice: e.target.value })
                      }
                    >
                      <option value="any">Any</option>
                      <option value="mild">Mild</option>
                      <option value="spicy">Spicy</option>
                    </select>
                  </label>
                  <label>
                    Cuisine
                    <input
                      value={prefs.cuisine || ""}
                      onChange={(e) =>
                        update({ ...prefs, cuisine: e.target.value })
                      }
                      placeholder="Any"
                    />
                  </label>
                </div>
              )}
              <button
                type="button"
                onClick={() =>
                  update({ enabled: false, spice: "any", cuisine: "" })
                }
              >
                Clear preferences & disable memory
              </button>
            </>
          )}
        </>
      )}
      {error && <p role="alert">{error}</p>}
      <button disabled={busy} className="primary">
        {busy
          ? "Saving…"
          : auth
            ? signup
              ? "Create account"
              : "Log in"
            : "Save preferences"}
      </button>
    </form>
  );
}
function BudgetDetails({
  cart,
  canPrepare,
  hasDraft,
  prepare,
  preferences,
  refresh,
}: {
  cart: Basket;
  canPrepare: boolean;
  hasDraft: boolean;
  prepare: () => void;
  preferences: React.MouseEventHandler<HTMLButtonElement>;
  refresh: () => void;
}) {
  const capKnown = cart.order_limit !== undefined;
  const canManage = cart.host && !cart.closed;
  return (
    <div className="form">
      <p>
        <b>Current effective limit: ₹{cart.budget}</b>
        <br />
        ₹{cart.total} spent
      </p>
      <p>
        <b>Explicit order cap:</b>{" "}
        {!capKnown
          ? "Unavailable. Reopen the cart to refresh."
          : cart.order_limit === null
            ? "Not set"
            : "₹" + cart.order_limit}
      </p>
      {canManage ? (
        <>
          <p>
            <b>Your saved budget: ₹{cart.owner_saved_budget}</b>
            <br />
            Your saved budget is your usual spending preference, while an
            explicit order cap applies to this cart. The effective limit is
            the lower of that cap and your saved budget (or an already-approved
            one-time allowance). Changing the saved budget cannot override
            an explicit cap.
          </p>
          <p className="fine">
            To change this cart's cap deliberately, prepare the limit command
            below, enter the amount (0–999999) and send it in chat. This does not change
            your saved budget. Review the cart again before confirming.
          </p>
          <button
            className="primary"
            disabled={!capKnown || !canPrepare || hasDraft}
            onClick={prepare}
          >
            Prepare order-limit change in chat
          </button>
          {hasDraft && (
            <small>Finish or clear your current chat draft first.</small>
          )}
          <small>Nothing changes until you review and send the command.</small>
        </>
      ) : (
        <p>
          {cart.closed
            ? "This cart is closed."
            : "Only the group host can change the group order limit. Your saved budget does not change the group's limit."}
        </p>
      )}
      <small>Checked when opened. Refresh to check for changes from another tab.</small>
      <button type="button" onClick={refresh}>Refresh budget</button>
      <button type="button" onClick={preferences}>
        Edit my saved budget in Preferences
      </button>
    </div>
  );
}
function App() {
  const joiningGroup = useRef(false);
  const [user, U] = useState<User>(),
    [cart, C] = useState<Basket>(),
    [budgetView, setBudgetView] = useState<BudgetRead>(),
    [profileView, setProfileView] = useState<ProfileRead>(),
    [orders, O] = useState<Order[]>([]),
    [historyState, historyStatus] = useState<
      "loading" | "ready" | "unavailable"
    >("loading"),
    [recovery, setRecovery] = useState<
      "checking" | "unavailable" | "checked" | null
    >(null),
    [msg, M] = useState<Chat[]>([]),
    [modal, show] = useState(""),
    [input, I] = useState(""),
    [busy, B] = useState(false),
    [err, E] = useState(""),
    [group, G] = useState(""),
    [groups, groupsSet] = useState<Group[]>([]),
    [link, L] = useState(""),
    [listen, mic] = useState(false),
    [sound, voice] = useState(false),
    [search, Q] = useState(""),
    [shared, share] = useState(false),
    [startup, setStartup] = useState<"loading" | "unavailable">("loading"),
    [inviting, setInviting] = useState(false),
    [groupNotice, setGroupNotice] = useState(""),
    [sessionChanging, setSessionChanging] = useState(false);
  const [navigationCollapsed, setNavigationCollapsed] = useState(false);
  const [cartCollapsed, setCartCollapsed] = useState(false);
  const navigationPane = useRef<HTMLElement>(null),
    cartPane = useRef<HTMLElement>(null),
    navigationToggle = useRef<HTMLButtonElement>(null),
    cartPaneToggle = useRef<HTMLButtonElement>(null),
    navigationDrawerToggle = useRef<HTMLButtonElement>(null),
    cartDrawerToggle = useRef<HTMLButtonElement>(null);
  const bootstrapping = useRef(false),
    issuingInvite = useRef(false);
  const scroll = useRef<HTMLDivElement>(null),
    rec = useRef<any>(null),
    textbox = useRef<HTMLInputElement>(null),
    modalOpener = useRef<HTMLButtonElement>(null);

  // Keep keyboard focus on a usable control when the responsive breakpoint
  // replaces a desktop pane with its existing drawer (or vice versa).
  useEffect(() => {
    if (!user?.id) return;
    let lastFocused = document.activeElement;
    const remember = (event: FocusEvent) => {
      if (event.target instanceof Element) lastFocused = event.target;
    };
    document.addEventListener("focusin", remember);
    const panes = [
      {
        media: window.matchMedia("(max-width: 1040px)"),
        pane: navigationPane,
        desktop: navigationToggle,
        drawer: navigationDrawerToggle,
      },
      {
        media: window.matchMedia("(max-width: 810px)"),
        pane: cartPane,
        desktop: cartPaneToggle,
        drawer: cartDrawerToggle,
      },
    ];
    const cleanups = panes.map(({ media, pane, desktop, drawer }) => {
      const onChange = () => {
        const active = document.activeElement;
        const focused = active === document.body ? lastFocused : active;
        const wasInPane = focused === desktop.current || (focused && pane.current?.contains(focused));
        const target = media.matches
          ? (wasInPane ? drawer.current : null)
          : (focused === drawer.current ? desktop.current : null);
        if (target?.getClientRects().length) target.focus({ preventScroll: true });
      };
      media.addEventListener("change", onChange);
      return () => media.removeEventListener("change", onChange);
    });
    return () => {
      document.removeEventListener("focusin", remember);
      cleanups.forEach((cleanup) => cleanup());
    };
  }, [user?.id]);

  // A mobile drawer can be replaced by another dialog. Return to the
  // original page control, not a button inside that now-unmounted drawer.
  useLayoutEffect(() => {
    if (modal || !modalOpener.current) return;
    const opener = modalOpener.current;
    modalOpener.current = null;
    const canFocus = (el: HTMLElement | null): el is HTMLElement =>
      !!el &&
      el.isConnected &&
      el.getClientRects().length > 0 &&
      !el.matches(":disabled") &&
      getComputedStyle(el).visibility !== "hidden";
    const target = [
      opener,
      opener === navigationDrawerToggle.current ? navigationToggle.current : null,
      opener === cartDrawerToggle.current ? cartPaneToggle.current : null,
      navigationPane.current?.contains(opener) ? navigationDrawerToggle.current : null,
      cartPane.current?.contains(opener) ? cartDrawerToggle.current : null,
      textbox.current,
      document.querySelector<HTMLButtonElement>("header .location"),
    ].find(canFocus);
    target?.focus({ preventScroll: true });
  }, [modal]);

  const active = orders.find(
    (o) => !["DELIVERED", "CANCELLED"].includes(o.status),
  );
  const error = (e: unknown) => E(e instanceof Error ? e.message : String(e));
  const orderRead = useRef(0),
    cartRead = useRef(0),
    budgetRead = useRef(0),
    profileRead = useRef(0);
  const activeModal = useRef(modal);
  activeModal.current = modal;
  const recoveryAccount = useRef<string | null>(null);
  const recoveryRead = useRef<{ owner: string; scope: string; cartId: string } | null>(null);
  const checking = useRef(false),
    sending = useRef(false);
  const view = useRef({ user: user?.id, group });
  view.current = { user: user?.id, group };
  // A mounted view owns its own conversational context. Never persist this
  // identifier in shared/local storage or restore it into a blank transcript.
  const chatView = useRef("");
  if (!chatView.current) chatView.current = crypto.randomUUID();
  const visibleVersion = useRef({ generation: 0, revision: 0 });
  const activeTurn = useRef<{ id: string; controller: AbortController } | null>(null);
  const resetting = useRef(false);
  const preparedBudget = useRef<{
    owner: string; cartId: string; scope: string; prefix: string;
  } | null>(null);
  function rotateChatView() {
    // A prepared command and in-flight modal reads belong to the old view.
    // Preserve ordinary drafts, not an order-limit command from another chat.
    if (preparedBudget.current) {
      preparedBudget.current = null;
      I("");
    }
    ++budgetRead.current;
    ++profileRead.current;
    setBudgetView(undefined);
    setProfileView(undefined);
    const old = activeTurn.current;
    activeTurn.current = null;
    old?.controller.abort();
    chatView.current = crypto.randomUUID();
    visibleVersion.current = { generation: 0, revision: 0 };
    sending.current = false;
    resetting.current = false;
    B(false);
    rec.current?.abort?.();
    window.speechSynthesis?.cancel();
  }
  const recoveryPending = recovery === "checking" || recovery === "unavailable";
  // A current-state read is not a receipt proving that the interrupted action
  // completed. Only describe a cart read in the account and view it verified.
  const recoveredCart = recovery === "checked" && historyState === "ready" &&
    recoveryRead.current?.owner === user?.id && recoveryRead.current?.scope === chatView.current &&
    recoveryRead.current?.cartId === (group || user?.id) && cart?.cart_id === recoveryRead.current?.cartId
    ? cart : undefined;
  const recoveredCount = recoveredCart?.items.reduce((n, item) => n + item.quantity, 0) ?? 0;

  // A prepared limit command is bound to the view that requested it. A
  // customer can edit the amount, but must not carry that command into a
  // different account or personal/group cart. Ordinary drafts are untouched.
  useLayoutEffect(() => {
    const draft = preparedBudget.current;
    if (draft && (draft.owner !== user?.id || draft.cartId !== (group || user?.id) || draft.scope !== chatView.current)) {
      preparedBudget.current = null;
      I("");
      E("The prepared order-limit command was cleared because your cart changed.");
    }
  }, [user?.id, group]);

  function preparedBudgetReady(text: string) {
    const draft = preparedBudget.current;
    if (!draft) return true;
    if (draft.scope !== chatView.current || draft.owner !== view.current.user ||
        draft.cartId !== (view.current.group || view.current.user)) return false;
    const amount = text.slice(draft.prefix.length).trim();
    return text.startsWith(draft.prefix) && /^\d{1,6}$/.test(amount);
  }
  function editDraft(text: string) {
    const draft = preparedBudget.current;
    if (draft && !text.startsWith(draft.prefix) && text !== draft.prefix.trimEnd()) {
      // Replacing the command with unrelated text restores an ordinary draft.
      preparedBudget.current = null;
    }
    I(text);
  }

  async function readHistory() {
    const read = ++orderRead.current;
    historyStatus("loading");
    try {
      const list = await api("orders");
      if (!Array.isArray(list)) throw Error("Order history unavailable.");
      if (read !== orderRead.current) return;
      O(list);
      historyStatus("ready");
    } catch (e) {
      if (read !== orderRead.current) return;
      O([]);
      historyStatus("unavailable");
      error(e);
    }
  }
  function load() {
    void readHistory();
    api("groups").then(groupsSet).catch(error);
  }
  async function bootstrap() {
    if (bootstrapping.current || currentAccountId || accountTransitioning)
      return;
    bootstrapping.current = true;
    setStartup("loading");
    try {
      let u: User;
      try {
        u = await api("me", undefined, "GET", true);
      } catch (e) {
        // An outage must not replace an existing signed-in session.
        if (!(e instanceof ApiError && e.status === 401)) throw e;
        u = await api("auth/demo", {}, "POST", true);
      }
      if (accountTransitioning) return;
      if (!u?.id || !u.profile) throw Error("Invalid session response.");
      currentAccountId = u.id;
      U(u);
      load();
    } catch {
      if (!accountTransitioning) setStartup("unavailable");
    } finally {
      bootstrapping.current = false;
    }
  }
  function refresh() {
    const read = ++cartRead.current;
    const owner = view.current.user;
    const selected = view.current.group;
    api("cart" + (selected ? "?cart_id=" + selected : ""))
      .then((basket) => {
        if (
          read === cartRead.current &&
          owner === view.current.user &&
          selected === view.current.group
        )
          C(basket);
      })
      .catch(error);
  }
  function refreshProfile() {
    const owner = view.current.user;
    if (!owner || accountTransitioning) return;
    const scope = chatView.current;
    const read = ++profileRead.current;
    setProfileView({ owner, scope, status: "loading" });
    const current = () => read === profileRead.current && scope === chatView.current &&
      view.current.user === owner && activeModal.current === "profile" &&
      !accountTransitioning;
    api("me")
      .then((profile: User) => {
        if (!current()) return;
        if (profile?.id !== owner || !profile.profile || typeof profile.name !== "string")
          throw Error("Current preferences unavailable.");
        setProfileView({ owner, scope, status: "ready", profile });
        U(profile);
      })
      .catch(() => {
        if (current()) setProfileView({ owner, scope, status: "unavailable" });
      });
  }
  function refreshBudget() {
    const owner = view.current.user;
    const selected = view.current.group;
    const cartId = selected || owner;
    if (!owner || !cartId || accountTransitioning) return;
    const scope = chatView.current;
    const read = ++budgetRead.current;
    const version = ++cartRead.current;
    setBudgetView({ owner, cartId, scope, status: "loading" });
    const current = () => read === budgetRead.current && scope === chatView.current &&
      view.current.user === owner && view.current.group === selected &&
      activeModal.current === "budget" && !accountTransitioning;
    api("cart" + (selected ? "?cart_id=" + encodeURIComponent(selected) : ""))
      .then((basket: Basket) => {
        if (!current()) return;
        if (
          basket?.cart_id !== cartId || !Array.isArray(basket.items) ||
          typeof basket.revision !== "number" || typeof basket.budget !== "number" ||
          typeof basket.total !== "number" || typeof basket.host !== "boolean" ||
          (basket.order_limit !== null && typeof basket.order_limit !== "number") ||
          (basket.host && typeof basket.owner_saved_budget !== "number")
        ) throw Error("Current budget unavailable.");
        setBudgetView({ owner, cartId, scope, status: "ready", basket });
        if (version === cartRead.current) {
          // A delayed HTTP response cannot overwrite a newer group event.
          C((previous) => previous?.cart_id === cartId &&
            previous.revision > basket.revision ? previous : basket);
        }
      })
      .catch(() => {
        if (current()) setBudgetView({ owner, cartId, scope, status: "unavailable" });
      });
  }
  // Repeat the read if a newer cart revision arrives while the details are
  // open. Do not display either an older snapshot or another cart as current.
  useEffect(() => {
    if (
      modal === "budget" && budgetView?.status === "ready" && budgetView.basket &&
      cart?.cart_id === budgetView.cartId && cart.revision > budgetView.basket.revision
    ) refreshBudget();
  }, [modal, cart?.cart_id, cart?.revision, budgetView]);

  // A lost receipt is not evidence of a failed checkout. Never replay the
  // mutation: invalidate older reads and reconcile the actual account state.
  async function reconcileInterruptedTurn(owner: string) {
    if (checking.current || owner !== view.current.user) return;
    checking.current = true;
    recoveryAccount.current = owner;
    recoveryRead.current = null;
    const selected = view.current.group;
    const scope = chatView.current;
    const orderVersion = ++orderRead.current;
    const cartVersion = ++cartRead.current;
    setRecovery("checking");
    historyStatus("loading");
    try {
      const sameAccount = async () =>
        (await api("me")).id === owner && view.current.user === owner;
      if (!(await sameAccount())) throw Error("Account changed");
      async function readCart(path: string, expectedCart: string): Promise<Basket> {
        const basket = await api(path);
        const integer = (value: unknown, minimum = 0): value is number =>
          typeof value === "number" && Number.isSafeInteger(value) && value >= minimum;
        // A successful transport alone does not qualify malformed/faulted data
        // to describe the current cart or enable a new Review action.
        if (!Array.isArray(basket?.items) || basket.cart_id !== expectedCart ||
            !integer(basket.total) || !integer(basket.revision) || !integer(basket.budget) ||
            typeof basket.host !== "boolean" || typeof basket.closed !== "boolean" ||
            typeof basket.group !== "boolean" || !Array.isArray(basket.blockers) ||
            !basket.blockers.every((item: unknown) => typeof item === "string") ||
            !Array.isArray(basket.members) || !basket.members.every((item: unknown) => typeof item === "string") ||
            !basket.items.every((line: Line) => line && typeof line.line_id === "string" &&
              typeof line.name === "string" && integer(line.quantity, 1) && integer(line.subtotal) &&
              typeof line.mine === "boolean" && typeof line.shared === "boolean" &&
              typeof line.contributor === "string") ||
            basket.total !== basket.items.reduce((sum: number, line: Line) => sum + line.subtotal, 0))
          throw Error("Cart unavailable or changed.");
        return basket;
      }
      const results = await Promise.allSettled([
        api("orders").then((list) => {
          if (!Array.isArray(list)) throw Error("Order history unavailable.");
          return list;
        }),
        readCart("cart" + (selected ? "?cart_id=" + selected : ""), selected || owner).then(
          async (basket) => {
            if (selected && basket.closed)
              return { basket: await readCart("cart", owner), closed: true };
            return { basket, closed: false };
          },
        ),
      ]);
      if (
        !(await sameAccount()) ||
        selected !== view.current.group ||
        scope !== chatView.current ||
        orderVersion !== orderRead.current ||
        cartVersion !== cartRead.current
      )
        throw Error("Account or cart changed");
      const [history, basket] = results;
      if (history.status === "fulfilled") {
        O(history.value);
        historyStatus("ready");
      } else {
        O([]);
        historyStatus("unavailable");
      }
      if (basket.status === "fulfilled") {
        C(basket.value.basket);
        if (basket.value.closed) {
          rotateChatView();
          G("");
          L("");
          share(false);
        }
      }
      if (history.status === "fulfilled" && basket.status === "fulfilled") {
        recoveryRead.current = { owner, scope: chatView.current, cartId: basket.value.basket.cart_id };
        setRecovery("checked");
      } else setRecovery("unavailable");
    } catch {
      if (owner === view.current.user) {
        if (orderVersion === orderRead.current) {
          O([]);
          historyStatus("unavailable");
        }
        setRecovery("unavailable");
      }
    } finally {
      checking.current = false;
    }
  }
  useEffect(() => {
    if (recoveryAccount.current && recoveryAccount.current !== user?.id) {
      recoveryAccount.current = null;
      recoveryRead.current = null;
      setRecovery(null);
    }
  }, [user?.id]);
  function newGroup(id: string) {
    rotateChatView();
    ++cartRead.current;
    setGroupNotice("");
    G(id);
    M([]);
    C(undefined);
    share(false);
    L("");
    show("");
    load();
  }
  useEffect(() => {
    function reloadAccount() {
      setSessionChanging(true);
      try {
        rotateChatView();
      } finally {
        location.reload();
      }
    }
    const onStorage = (e: StorageEvent) => {
      if (e.key === ACCOUNT_SIGNAL && e.newValue) invalidateAccount();
    };
    let channel: BroadcastChannel | undefined;
    window.addEventListener(ACCOUNT_INVALIDATED, reloadAccount);
    window.addEventListener("storage", onStorage);
    try {
      channel = new BroadcastChannel(ACCOUNT_SIGNAL);
      channel.onmessage = invalidateAccount;
    } catch {
      // Storage event and focus/visibility checks still provide recovery.
    }
    let checking = false;
    async function validateAccount() {
      if (
        !currentAccountId ||
        accountTransitioning ||
        checking ||
        document.visibilityState !== "visible"
      )
        return;
      checking = true;
      try {
        const actual: User = await api("me", undefined, "GET", true);
        if (actual.id !== currentAccountId) invalidateAccount();
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) invalidateAccount();
        else if (!accountTransitioning) error(e);
      } finally {
        checking = false;
      }
    }
    window.addEventListener("focus", validateAccount);
    window.addEventListener("pageshow", validateAccount);
    document.addEventListener("visibilitychange", validateAccount);
    void bootstrap();
    return () => {
      channel?.close();
      window.removeEventListener(ACCOUNT_INVALIDATED, reloadAccount);
      window.removeEventListener("storage", onStorage);
      window.removeEventListener("focus", validateAccount);
      window.removeEventListener("pageshow", validateAccount);
      document.removeEventListener("visibilitychange", validateAccount);
    };
  }, []);
  useEffect(() => {
    if (!user || busy) return;
    async function joinFromHash() {
      if (accountTransitioning) return;
      const code = new URLSearchParams(location.hash.slice(1)).get("join");
      if (!code || joiningGroup.current) return;
      history.replaceState(null, "", "/");
      joiningGroup.current = true;
      B(true);
      try {
        const joined = await api("groups/join", { invite: code });
        newGroup(joined.cart_id);
      } catch (e) {
        error(e);
      } finally {
        joiningGroup.current = false;
        B(false);
      }
    }
    window.addEventListener("hashchange", joinFromHash);
    void joinFromHash();
    return () => window.removeEventListener("hashchange", joinFromHash);
  }, [user?.id, busy]);
  useEffect(() => {
    if (!user) return;
    refresh();
    if (!group) return;
    const s = new EventSource("/api/events?cart_id=" + group);
    s.onmessage = (e) => {
      if (accountTransitioning) return;
      const x = JSON.parse(e.data);
      if (view.current.group !== group || view.current.user !== user.id) return;
      if (x.closed) {
        s.close();
        // The sender or receipt readback owns checkout-related closure.
        if (!sending.current && !checking.current) newGroup("");
      } else if (!checking.current) {
        C(x);
      }
    };
    return () => s.close();
  }, [user?.id, group]);
  useEffect(() => {
    if (!active || historyState !== "ready") return;
    const owner = view.current.user;
    const s = new EventSource("/api/events?order_id=" + active.order_id);
    s.onmessage = (e) => {
      if (accountTransitioning) return;
      const x: Order = JSON.parse(e.data);
      if (owner !== view.current.user) return;
      O((list) =>
        list.map((o) => {
          if (
            o.order_id !== x.order_id ||
            ["CANCELLED", "DELIVERED"].includes(o.status)
          )
            return o;
          return x.status === "CANCELLED" ||
            statuses.indexOf(x.status) >= statuses.indexOf(o.status)
            ? x
            : o;
        }),
      );
      if (x.status === "DELIVERED" || x.status === "CANCELLED") s.close();
    };
    return () => s.close();
  }, [active?.order_id, historyState]);
  useEffect(() => {
    if (scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight;
  }, [msg]);
  useEffect(() => {
    if (!err) return;
    const id = setTimeout(() => E(""), 5500);
    return () => clearTimeout(id);
  }, [err]);
  async function send(text = input, selection?: ChatSelection) {
    if (!text.trim() || busy || !user || accountTransitioning || resetting.current) return;
    if (
      sending.current ||
      recoveryPending ||
      (recovery === "checked" && text !== "Review cart")
    ) return;
    const draft = preparedBudget.current;
    if (draft && (draft.owner !== user.id || draft.cartId !== (group || user.id) ||
                  draft.scope !== chatView.current)) {
      preparedBudget.current = null;
      I("");
      E("The prepared order-limit command belonged to another chat. Prepare it again here.");
      return;
    }
    if (text === input && !selection && !preparedBudgetReady(text)) return;
    // Clear only after this turn actually passes admission.
    preparedBudget.current = null;
    I("");
    sending.current = true;
    const rid = crypto.randomUUID(), scope = chatView.current;
    const owner = user.id, selectedGroup = group;
    const controller = new AbortController();
    activeTurn.current = { id: rid, controller };
    const current = () => !accountTransitioning && activeTurn.current?.id === rid &&
      chatView.current === scope && view.current.user === owner && view.current.group === selectedGroup;
    setRecovery(null);
    B(true);
    show("");
    E("");
    window.speechSynthesis?.cancel();
    M((old) => [
      ...old,
      {
        mine: true,
        text: text.replace(
          /^(add|shared) D[0-9]+$/i,
          shared ? "Add shared dish" : "Add selected dish",
        ),
      },
      { text: "", trace: [], turnId: rid },
    ]);
    const last = (fn: (x: Chat) => Chat) => {
      if (!current()) return;
      // queued React updates can run after finally clears activeTurn. Match
      // the immutable placeholder ID, not the array's latest entry.
      M((a) => chatView.current === scope && view.current.user === owner && view.current.group === selectedGroup
        ? a.map((message) => message.turnId === rid ? { ...fn(message), turnId: rid } : message)
        : a);
    };
    let receivedDone = false;
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...accountHeaders() },
        signal: controller.signal,
        body: JSON.stringify({
          text,
          cart_id: selectedGroup || null,
          request_id: rid,
          view_id: scope,
          ...(selection ? { selection } : {}),
        }),
      });
      if (!current()) return;
      if (!res.ok) {
        const failure = await res.clone().json().catch(() => ({}));
        if (!current()) return;
        if (res.status === 401 || failure.code === "ACCOUNT_CHANGED") invalidateAccount();
        if (["STALE_SELECTION", "INVALID_SELECTION"].includes(failure.code)) {
          // Validation failed before a mutation was admitted. Keep the cart
          // and tell the customer to select from fresh results.
          receivedDone = true;
          last(() => ({ text: failure.message || "These options are no longer current. Ask for fresh suggestions.", kind: "blocked" }));
          return;
        }
        throw Error(failure.message || "Message failed. Review your cart before retrying.");
      }
      if (!res.body) throw Error("Reply unavailable. Review your cart before retrying.");
      const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
      let carry = "";
      while (true) {
        const { value, done } = await reader.read();
        if (!current()) {
          await reader.cancel();
          return;
        }
        if (done) break;
        const parts = (carry + value).split("\n");
        carry = parts.pop() || "";
        for (const row of parts) {
          if (!row) continue;
          if (!current()) return;
          const x = JSON.parse(row);
          if (x.error) throw Error(x.error);
          if (x.tool)
            last((m) => ({ ...m, trace: [...(m.trace || []), x.tool] }));
          if (x.delta) last((m) => ({ ...m, text: m.text + x.delta }));
          if (x.done) {
            if (x.request_id !== undefined && x.request_id !== rid)
              throw Error("A newer chat has replaced this reply.");
            if (typeof x.generation === "number" && typeof x.revision === "number") {
              const prior = visibleVersion.current;
              if (x.generation < prior.generation ||
                  (x.generation === prior.generation && x.revision < prior.revision))
                throw Error("A newer chat has replaced this reply.");
              visibleVersion.current = { generation: x.generation, revision: x.revision };
            }
            receivedDone = true;
            last(() => x.done);
            if (sound && "speechSynthesis" in window) {
              const v = new SpeechSynthesisUtterance(x.done.text);
              v.lang = "en-IN";
              window.speechSynthesis.speak(v);
            }
            if (x.done.order) {
              load();
              if (selectedGroup) {
                newGroup("");
                // A completed receipt is useful history, but the personal
                // cart now has a fresh conversation and no old options.
                M([x.done]);
                return;
              }
            }
            if (x.done.kind === "memory") api("me").then((updated) => {
              if (chatView.current === scope && view.current.user === owner) U(updated);
            }).catch(error);
          }
        }
      }
      if (!receivedDone) throw Error("Reply ended before receipt");
    } catch {
      if (!current()) return;
      if (!receivedDone) {
        last(() => ({
          text: "The reply was interrupted. The action may have completed; check your order history and cart before retrying.",
          kind: "blocked",
        }));
        await reconcileInterruptedTurn(user.id);
      }
    } finally {
      if (current()) {
        activeTurn.current = null;
        sending.current = false;
        B(false);
        if (receivedDone) refresh();
        textbox.current?.focus();
      }
    }
  }
  function dictate() {
    if (listen) {
      rec.current?.stop();
      return;
    }
    const Factory =
      (window as any).SpeechRecognition ||
      (window as any).webkitSpeechRecognition;
    if (!Factory) {
      E("This browser has no voice input. You can type instead.");
      return;
    }
    window.speechSynthesis?.cancel();
    const api = new Factory();
    rec.current = api;
    api.lang = "en-IN";
    api.onresult = (e: any) => {
      editDraft(e.results[0][0].transcript);
      textbox.current?.focus();
    };
    api.onerror = () => {
      mic(false);
      E("Couldn’t hear you. Check the microphone or type instead.");
    };
    api.onend = () => mic(false);
    mic(true);
    api.start();
  }
  async function edit(line: Line, qty: number) {
    if (!cart || busy || recoveryPending) return;
    B(true);
    E("");
    try {
      const updated =
        qty > 0
          ? await api(
              "cart/items/" + encodeURIComponent(line.line_id),
              {
                cart_id: group || null,
                quantity: qty,
                expected_revision: cart.revision,
              },
              "PATCH",
            )
          : await api("cart/items", {
              line_id: line.line_id,
              cart_id: group || null,
              expected_revision: cart.revision,
              operation: "remove",
            });
      C(updated);
      M((old) => [
        ...old,
        {
          text:
            qty > 0
              ? "Cart updated. Review the new total before ordering."
              : "Item removed. Review your updated cart before ordering.",
        },
      ]);
    } catch (e) {
      error(e);
      refresh();
    } finally {
      B(false);
    }
  }
  function pick(id: string, set?: ResultSet) {
    const isShared = !!(group && shared);
    send((isShared ? "shared " : "add ") + id, {
      dish_id: id, result_set_id: set?.id ?? null, shared: isShared,
    });
  }
  async function invite() {
    if (busy || recoveryPending || issuingInvite.current) return;
    issuingInvite.current = true;
    setInviting(true);
    setGroupNotice("");
    E("");
    try {
      const res = await api("groups", { cart_id: group || null });
      if (!group) newGroup(res.cart_id);
      L(location.origin + "/#join=" + res.invite);
      show("group");
    } catch (e) {
      // Native dialogs are in the browser's top layer. Keep this action's
      // error inside the group dialog, and don't let it leak into another one.
      if (activeModal.current === "group")
        setGroupNotice(e instanceof Error ? e.message : String(e));
      else if (!activeModal.current) error(e);
    } finally {
      issuingInvite.current = false;
      setInviting(false);
    }
  }
  function track(o: Order) {
    return (
      <div key={o.order_id} className="order">
        <small>
          #{o.order_id.slice(0, 7)} · ₹{o.total}
        </small>
        <strong>{o.restaurant}</strong>
        <div>{o.items.map((i) => i.quantity + " × " + i.name).join(", ")}</div>
        <p className="capitalize">{pretty(o.status)}</p>
        {o.status !== "CANCELLED" && (
          <div className="flex gap-1 my-2">
            {statuses.map((s, i) => (
              <i
                key={s}
                className={i <= statuses.indexOf(o.status) ? "done" : ""}
              />
            ))}
          </div>
        )}
        {o.can_cancel && (
          <button
            onClick={() =>
              api("orders/" + o.order_id + "/cancel", {})
                .then(load)
                .catch(error)
            }
          >
            Cancel order
          </button>
        )}
      </div>
    );
  }
  const profile = user?.profile;
  const freshBudget = budgetView?.status === "ready" &&
    budgetView.owner === user?.id && budgetView.cartId === (group || user?.id) &&
    budgetView.scope === chatView.current &&
    (cart?.cart_id !== budgetView.cartId ||
      cart.revision <= (budgetView.basket?.revision ?? -1))
    ? budgetView.basket
    : undefined;
  const resetInFlight = busy && resetting.current;
  const open =
    (id: string): React.MouseEventHandler<HTMLButtonElement> =>
    (event) => {
      // An asynchronous New chat must finish before a different view opens.
      // The ref closes the click-before-render window as well as disabled controls.
      if (resetting.current) return;
      if (id && !modal) modalOpener.current = event.currentTarget;
      E("");
      setGroupNotice("");
      show(id);
      if (id === "budget") refreshBudget();
      if (id === "profile") refreshProfile();
    };
  const side = (desktop = false) => (
    <>
      <div className="brand">
        <Genie size={43} />
        <b>
          Twiggy<span>.</span>
        </b>
        {desktop && (
          <IconBtn
            title={navigationCollapsed ? "Expand navigation" : "Collapse navigation"}
            cls="pane-toggle navigation-pane-toggle"
            buttonRef={navigationToggle}
            expanded={!navigationCollapsed}
            controls="workspace-navigation"
            onClick={() => setNavigationCollapsed((collapsed) => !collapsed)}
          >
            {navigationCollapsed ? <PanelLeftOpen /> : <PanelLeftClose />}
          </IconBtn>
        )}
      </div>
      <button
        className="new"
        aria-label="New chat"
        title={desktop && navigationCollapsed ? "New chat" : undefined}
        disabled={!user || busy || recoveryPending || sessionChanging}
        onClick={async () => {
          if (resetting.current || sending.current || !user) return;
          const scope = chatView.current, owner = user.id, selected = group;
          resetting.current = true;
          B(true);
          E("");
          try {
            await api("chat/reset", { cart_id: selected || null, view_id: scope });
            if (chatView.current !== scope || view.current.user !== owner || view.current.group !== selected) return;
            rotateChatView();
            setRecovery(null);
            show("");
            M([]);
            I("");
            setTimeout(() => textbox.current?.focus(), 60);
          } catch (e) {
            if (chatView.current === scope)
              E("Couldn't start a new chat. Your current conversation is still here; try New chat again.");
          } finally {
            if (chatView.current === scope) {
              resetting.current = false;
              B(false);
            }
          }
        }}
      >
        <Plus />
        <span className="pane-label">New chat</span>
      </button>
      {resetInFlight && <small className="pane-status" role="status">Starting a new chat…</small>}
      <section>
        <small>Workspace</small>
        <button disabled={resetInFlight} onClick={open("")} className="nav current"
          aria-label="Genie chat" aria-current="page" title={desktop && navigationCollapsed ? "Genie chat" : undefined}>
          <MessageCircle />
          <span className="pane-label">Genie chat</span>
        </button>
        <button disabled={resetInFlight} onClick={open("browse")} className="nav"
          aria-label="Explore menus" title={desktop && navigationCollapsed ? "Explore menus" : undefined}>
          <Utensils />
          <span className="pane-label">Explore menus</span>
        </button>
        <button disabled={resetInFlight} onClick={open("orders")} className="nav"
          aria-label="My orders" title={desktop && navigationCollapsed ? "My orders" : undefined}>
          <History />
          <span className="pane-label">My orders</span>
        </button>
        <button disabled={resetInFlight} onClick={open("group")} className="nav"
          aria-label="Group order" title={desktop && navigationCollapsed ? "Group order" : undefined}>
          <Users />
          <span className="pane-label">Group order</span>
        </button>
      </section>
      <div className="userbottom">
        <button className="nav" disabled={resetInFlight} onClick={open("profile")}
          aria-label="Preferences" title={desktop && navigationCollapsed ? "Preferences" : undefined}>
          <Settings2 />
          <span className="pane-label">Preferences</span>
        </button>
        <button
          className="user"
          disabled={resetInFlight}
          aria-label={desktop && navigationCollapsed ? (user?.demo ? "Sign in or join" : "Manage account") : undefined}
          title={desktop && navigationCollapsed ? (user?.demo ? "Sign in or join" : "Manage account") : undefined}
          onClick={open(user?.demo ? "auth" : "profile")}
        >
          <i>{user?.name.charAt(0).toUpperCase()}</i>
          <span>
            {user?.name}
            <small>{user?.demo ? "Sign in or join" : "Manage account"}</small>
          </span>
          <ChevronRight />
        </button>
        {user && !user.demo && (
          <button
            className="nav"
            aria-label="Log out"
            title={desktop && navigationCollapsed ? "Log out" : undefined}
            onClick={() =>
              api("auth/logout?as_guest=true", {})
                .then(publishAccountChange)
                .catch(error)
            }
          >
            <LogOut />
            <span className="pane-label">Log out</span>
          </button>
        )}
      </div>
    </>
  );
  const basket = (desktop = false) => (
    <>
      <div className="carttitle">
        <ShoppingBag />
        <h2>{group ? "Group cart" : "Your cart"}</h2>
        <span>
          {recoveryPending
            ? "…"
            : cart?.items.reduce((n, i) => n + i.quantity, 0) || 0}
        </span>
        {desktop && (
          <IconBtn
            title={cartCollapsed ? "Expand cart" : "Collapse cart"}
            cls="pane-toggle cart-pane-toggle"
            buttonRef={cartPaneToggle}
            expanded={!cartCollapsed}
            controls="workspace-cart"
            onClick={() => setCartCollapsed((collapsed) => !collapsed)}
          >
            {cartCollapsed ? <PanelRightOpen /> : <PanelRightClose />}
          </IconBtn>
        )}
      </div>
      {group && (
        <button className="groupinfo" disabled={resetInFlight} onClick={open("group")}>
          <Users />
          {cart?.members.length} members · {cart?.host ? "Host" : "Guest"}
          <ChevronRight />
        </button>
      )}
      {recoveryPending ? (
        <p role="status" className="px-4">
          Checking your cart and orders. Review them before continuing.
        </p>
      ) : !cart?.items.length ? (
        <div className="empty">
          <Bag />
          <h3>Your cart is empty</h3>
          <p>
            Tell Genie what you’re craving
            <br />
            to get started.
          </p>
          <button disabled={resetInFlight} onClick={open("browse")}>
            Explore menus <ArrowUpRight size={16} />
          </button>
        </div>
      ) : (
        <div className="lines">
          <h3>{cart.restaurant}</h3>
          <p className="flex items-center gap-1">
            <Clock3 size={15} /> {cart.eta_minutes} min estimated
          </p>
          {cart.items.map((l) => (
            <div key={l.line_id} className="line">
              <b>{l.name}</b>
              <div>₹{l.subtotal}</div>
              {cart.group && (
                <small>{l.shared ? "Shared" : l.contributor}</small>
              )}
              <div className="stepper">
                {l.mine && (
                  <IconBtn
                    title="Decrease"
                    onClick={() => edit(l, l.quantity - 1)}
                  >
                    {l.quantity === 1 ? <Trash2 /> : <Minus />}
                  </IconBtn>
                )}
                {l.quantity}
                {l.mine && (
                  <IconBtn
                    title="Increase"
                    onClick={() => edit(l, l.quantity + 1)}
                  >
                    <Plus />
                  </IconBtn>
                )}
              </div>
            </div>
          ))}
          <div className="sum">
            Total <b>₹{cart.total}</b>
          </div>
          {cart.blockers.length > 0 && (
            <p role="alert">
              Review restrictions · {cart.blockers.map(pretty).join(", ")}
            </p>
          )}
          {cart.host ? (
            <button
              className="primary w-full"
              disabled={busy || recoveryPending || !!cart.blockers.length}
              onClick={() => send("Review cart")}
            >
              Review order <ChevronRight />
            </button>
          ) : (
            <p>Only the host can place the order.</p>
          )}
        </div>
      )}
      {historyState === "ready" && active && (
        <div className="px-4">{track(active)}</div>
      )}
      <div className="budget" hidden={recoveryPending}>
        <div className="flex justify-between">
          <b>Order budget</b>
          <button
            aria-label="View order budget"
            title="View order budget"
            disabled={resetInFlight || !cart || cart.cart_id !== (group || user?.id)}
            onClick={open("budget")}
          >
            <SlidersHorizontal size={16} />
          </button>
        </div>
        <div className="bar">
          <div
            style={{
              width:
                Math.min(
                  100,
                  (100 * (cart?.total || 0)) / (cart?.budget || 1),
                ) + "%",
            }}
          />
        </div>
        <span>₹{cart?.total || 0} spent</span>
        <span className="float-right">
          ₹{cart?.budget ?? profile?.budget} limit
        </span>
      </div>
    </>
  );
  if (sessionChanging) return <p role="status">Refreshing your account…</p>;
  if (!user) {
    return (
      <main className="startup">
        <Genie size={108} />
        <h1>Welcome to Twiggy</h1>
        {startup === "loading" ? (
          <p role="status">Connecting to Twiggy…</p>
        ) : (
          <>
            <p role="alert">Could not connect to Twiggy.</p>
            <p>Try again to load your session.</p>
            <button className="primary" onClick={bootstrap}>
              Retry connection
            </button>
          </>
        )}
      </main>
    );
  }
  return (
    <div className={
      "shell" + (navigationCollapsed ? " navigation-collapsed" : "") +
      (cartCollapsed ? " cart-collapsed" : "")
    }>
      <aside
        ref={navigationPane} id="workspace-navigation"
        className="sidebar" aria-label="Workspace navigation"
      >
        {side(true)}
      </aside>
      <main>
        <header>
          <IconBtn
            title="Navigation" cls="mobile" buttonRef={navigationDrawerToggle}
            disabled={resetInFlight} onClick={open("menu")}
          >
            <Menu />
          </IconBtn>
          <div className="status">
            <b>Genie</b>
            <span>
              <i /> Online
            </span>
          </div>
          <button className="location" disabled={resetInFlight} onClick={open("profile")}>
            <MapPin />
            {profile?.city || "Locating…"}
            <ChevronDown />
          </button>
          <IconBtn
            cls="carttoggle" title="Open cart" buttonRef={cartDrawerToggle}
            disabled={resetInFlight} onClick={open("cart")}
          >
            <ShoppingBag />
            {!!cart?.items.length && <em>{cart.items.length}</em>}
          </IconBtn>
        </header>
        <div className="thread" ref={scroll}>
          {!msg.length ? (
            <div className="welcome">
              <Genie size={108} />
              <h1>
                What are you
                <br className="narrow" /> <em>craving?</em>
              </h1>
              <p>Find your next meal. I’ll handle the details.</p>
              <div className="prompts">
                {starts.map(([name, desc, text], i) => (
                  <button
                    key={name}
                    onClick={() => send(text)}
                    disabled={!user || busy || !!recovery}
                  >
                    <span className={"picture p" + i}>
                      <Plate kind={i} />
                    </span>
                    <span>
                      <b>{name}</b>
                      <small>{desc}</small>
                    </span>
                    <ArrowUpRight />
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="messages">
              {msg.map((m, i) => (
                <article key={i} className={m.mine ? "mine" : "theirs"}>
                  {!m.mine && <Genie size={40} />}
                  <div className="bubble">
                    {!!m.trace?.length && (
                      <details className="trace">
                        <summary>
                          <span>
                            {m.trace.length} tool call
                            {m.trace.length > 1 ? "s" : ""}
                          </span>
                        </summary>
                        {m.trace.map((t, j) => (
                          <small key={j}>
                            {pretty(t.name)} · {t.ms} ms · {pretty(t.code)}
                          </small>
                        ))}
                      </details>
                    )}
                    {m.text || <LoaderCircle className="animate-spin" />}
                    {m.options?.map((d) => (
                      <div key={d.id} className="dish">
                        <div>
                          <b>{d.name}</b>
                          <small>
                            {d.restaurant} · {d.eta_minutes} min · Spice{" "}
                            {d.spice_level}/5
                          </small>
                          <small>
                            {pretty(d.veg_type)} ·{" "}
                            {d.allergens.length
                              ? "Contains " + d.allergens.map(pretty).join(", ")
                              : "No listed allergens"}
                            {d.why?.length ? " · " + d.why.join(", ") : ""}
                          </small>
                        </div>
                        <button
                          aria-label={`Add ${d.name}, ₹${d.price}`}
                          disabled={busy || !!recovery || !m.result_set || i !== msg.length - 1 ||
                            !cart || cart.revision !== m.result_set.cart_revision || Date.now() / 1000 >= m.result_set.expires}
                          onClick={() => pick(d.id, m.result_set)}
                        >
                          ₹{d.price} <Plus />
                        </button>
                      </div>
                    ))}
                    {m.weather && <small>Weather by Open-Meteo</small>}
                    {m.cart?.items.map((l) => (
                      <div className="row" key={l.line_id}>
                        {l.quantity} × {l.name}
                        <b>₹{l.subtotal}</b>
                      </div>
                    ))}
                    {m.order &&
                      track(
                        orders.find((o) => o.order_id === m.order?.order_id) ||
                          m.order,
                      )}
                    {i === msg.length - 1 &&
                      !busy &&
                      !recoveryPending &&
                      ["preview", "second", "budget"].includes(
                        m.kind || "",
                      ) && (
                        <div className="actions">
                          <button
                            className="primary"
                            onClick={() => send("Yes")}
                          >
                            {m.kind === "budget"
                              ? "Raise once"
                              : m.kind === "second"
                                ? "Confirm again · ₹" + m.total
                                : "Confirm ₹" + m.cart?.total}
                          </button>
                          <button onClick={() => send("No")}>No thanks</button>
                        </div>
                      )}
                    {m.usage?.live === false && (
                      <small>
                        {fallbackText[m.usage.reason ?? ""] ?? "DeepSeek request failed"} · Local suggestions
                      </small>
                    )}
                  </div>
                </article>
              ))}
            </div>
          )}
        </div>
        <footer>
          {resetInFlight && !modal && (
            <p className="mobile" role="status">Starting a new chat…</p>
          )}
          {recovery && (
            <div role="status">
              <p>
                {recovery === "checking"
                  ? "Checking order history and cart. An action may already have completed."
                  : recovery === "unavailable"
                    ? "Could not verify the last action. Orders may still exist. Retry the status check before continuing."
                    : recoveredCart
                      ? `Order history and cart refreshed. Your current cart ${recoveredCount
                          ? `has ${recoveredCount} ${recoveredCount === 1 ? "item" : "items"} totaling ₹${recoveredCart.total}`
                          : "is empty"}. This does not confirm the interrupted action. Review the current cart or check your order history before trying again.`
                      : "The cart or chat changed after the check. Check the current cart and order history before continuing."}
              </p>
              {recovery === "checked" && recoveredCart && recoveredCount > 0 && recoveredCart.host &&
                !recoveredCart.closed && !recoveredCart.blockers.length && (
                  <button type="button" disabled={busy || resetInFlight || sessionChanging}
                    onClick={() => send("Review cart")}>
                    Review current cart
                  </button>
                )}
              {(recovery === "unavailable" || (recovery === "checked" && !recoveredCart)) && user && (
                <button onClick={() => reconcileInterruptedTurn(user.id)}>
                  Retry status check
                </button>
              )}
              <button disabled={resetInFlight} onClick={open("orders")}>View order history</button>
            </div>
          )}
          <div className="prefs">
            {group && (
              <button disabled={resetInFlight} onClick={open("group")}>
                <Users />
                Group
              </button>
            )}
            <button disabled={resetInFlight} onClick={open("profile")}>
              <Leaf />
              {diets[profile?.diet || "veg"]}
            </button>
            {!!profile?.allergens.length && (
              <button disabled={resetInFlight} onClick={open("profile")}>
                No {profile.allergens.map(pretty).join(", ")}
              </button>
            )}
            <button disabled={resetInFlight} onClick={open("profile")}>
              ₹{profile?.budget} saved budget
            </button>
          </div>
          <form
            className="composer"
            onSubmit={(e) => {
              e.preventDefault();
              send();
            }}
          >
            <input
              ref={textbox}
              aria-label="Message Genie"
              maxLength={800}
              value={input}
              onChange={(e) => editDraft(e.target.value)}
              disabled={busy || !!recovery}
              placeholder={
                listen
                  ? "Listening…"
                  : busy
                    ? "Checking…"
                    : "Ask Genie…"
              }
            />
            <button
              type="button"
              className={sound ? "icon on" : "icon"}
              title="Read replies aloud"
              aria-pressed={sound}
              onClick={() => {
                voice(!sound);
                window.speechSynthesis?.cancel();
              }}
            >
              <Volume2 />
            </button>
            <button
              type="button"
              className={listen ? "icon on" : "icon"}
              title="Dictate a message"
              disabled={busy || sessionChanging}
              onClick={(event) => {
                if (!localStorage.voiceNotice) open("voice")(event);
                else dictate();
              }}
            >
              {listen ? <AudioLines /> : <Mic />}
            </button>
            <button
              aria-label="Send"
              className="send"
              disabled={!input.trim() || !preparedBudgetReady(input) || busy || !!recovery || !user}
            >
              <ArrowUp />
            </button>
          </form>
          <p className="note">
            Simulated orders · You’ll always review before ordering.
          </p>
        </footer>
      </main>
      <aside ref={cartPane} id="workspace-cart" className="cart" aria-label="Cart">
        {basket(true)}
      </aside>
      {err && !modal && (
        <div className="toast" role="alert">
          {err}
        </div>
      )}
      {modal && user && (
        <Modal
          key={modal}
          close={() => {
            E("");
            setGroupNotice("");
            show("");
          }}
          notice={modal === "group" ? groupNotice || err : err}
          title={
            (
              {
                menu: "Menu",
                profile: "Your preferences",
                budget: "Order budget",
                cart: "Cart",
                group: "Group order",
                browse: "Explore menus",
                orders: "My orders",
                voice: "Voice input",
                auth: "Welcome to Twiggy",
              } as Record<string, string>
            )[modal]
          }
        >
          {modal === "menu" && <div className="mobilemenu">{side()}</div>}
          {modal === "cart" && basket()}
          {modal === "budget" && (
            freshBudget ? (
              <BudgetDetails
                cart={freshBudget}
                canPrepare={!busy && !recovery && !accountTransitioning}
                hasDraft={!!input.trim()}
                prepare={() => {
                  // This is a draft, not an order cap change. The customer
                  // must review and send the existing explicit host command.
                  if (
                    !freshBudget.host || freshBudget.closed || busy || recovery || input.trim() ||
                    accountTransitioning || freshBudget.cart_id !== (group || user.id) ||
                    view.current.user !== user.id || view.current.group !== group ||
                    budgetView?.scope !== chatView.current || freshBudget.order_limit === undefined
                  ) return;
                  const prefix = freshBudget.group ? "set group limit " : "set limit ";
                  // Do not copy a possibly stale amount into a new write.
                  // The customer enters the exact desired cap and sends it.
                  const command = prefix;
                  const scope = chatView.current;
                  preparedBudget.current = { owner: user.id, cartId: freshBudget.cart_id, scope, prefix };
                  show("");
                  I(command);
                  setTimeout(() => {
                    if (
                      view.current.user !== user.id || view.current.group !== group ||
                      chatView.current !== scope ||
                      activeModal.current || textbox.current?.value !== command
                    ) return;
                    textbox.current.focus();
                    textbox.current.setSelectionRange(prefix.length, command.length);
                  }, 60);
                }}
                preferences={open("profile")}
                refresh={refreshBudget}
              />
            ) : budgetView?.status === "unavailable" &&
              budgetView.owner === user.id && budgetView.cartId === (group || user.id) && budgetView.scope === chatView.current ? (
              <div className="form">
                <p role="alert">Current budget unavailable. Retry to see the latest cart limit.</p>
                <button type="button" onClick={refreshBudget}>Retry budget</button>
                <button type="button" onClick={open("profile")}>
                  Edit my saved budget in Preferences
                </button>
              </div>
            ) : (
              <p role="status">Loading the current cart budget…</p>
            )
          )}
          {modal === "auth" && (
            <ProfileEditor
              auth
              user={user}
              save={() => publishAccountChange()}
            />
          )}
          {modal === "profile" && (
            profileView?.status === "ready" && profileView.owner === user.id && profileView.scope === chatView.current && profileView.profile ? (
              <ProfileEditor
                user={profileView.profile}
                save={(u) => {
                  if (accountTransitioning || u.id !== view.current.user) {
                    invalidateAccount();
                    return;
                  }
                  if (profileView.scope !== chatView.current) return;
                  rotateChatView();
                  U(u);
                  show("");
                  M([]);
                  refresh();
                }}
              />
            ) : profileView?.status === "unavailable" && profileView.owner === user.id && profileView.scope === chatView.current ? (
              <div className="form">
                <p role="alert">Current preferences unavailable. Retry before making changes.</p>
                <button type="button" onClick={refreshProfile}>Retry preferences</button>
              </div>
            ) : (
              <p role="status">Loading your current preferences…</p>
            )
          )}
          {modal === "voice" && (
            <>
              <p>
                Your browser may send audio to a speech service. Check the
                transcript and press send when ready. No order is confirmed
                automatically.
              </p>
              <button
                className="primary mt-4"
                onClick={() => {
                  localStorage.voiceNotice = "yes";
                  show("");
                  dictate();
                }}
              >
                Start dictating
              </button>
            </>
          )}
          {modal === "orders" && (
            <>
              {historyState === "loading" ? (
                <p role="status">Checking order history…</p>
              ) : historyState === "unavailable" ? (
                <p role="status">
                  Order history unavailable. Orders may still exist.
                </p>
              ) : orders.length ? (
                orders.map(track)
              ) : (
                <p>No orders yet. Your first order will appear here.</p>
              )}
              {recovery === "unavailable" ? (
                <button onClick={() => reconcileInterruptedTurn(user.id)}>
                  Retry status check
                </button>
              ) : (
                historyState === "unavailable" && (
                  <button onClick={readHistory}>Retry order history</button>
                )
              )}
            </>
          )}
          {modal === "group" && (
            <div className="form">
              <p>
                Friends add their own dishes. Everyone’s allergens apply, and
                only the host can check out.
              </p>
              {group && (
                <>
                  <p>{cart?.members.join(", ")}</p>
                  <label className="flex gap-2">
                    <input
                      type="checkbox"
                      checked={shared}
                      onChange={(e) => share(e.target.checked)}
                    />
                    Use Add buttons for shared dishes
                  </label>
                  <button
                    disabled={busy || !!recovery}
                    onClick={() => newGroup("")}
                  >
                    Return to personal cart
                  </button>
                </>
              )}
              {(!group || cart?.host) && (
                <button
                  className="primary"
                  disabled={busy || !!recovery || inviting}
                  onClick={invite}
                >
                  <Link2 />
                  {group ? "Create new invite" : "Start a group"}
                </button>
              )}
              {link && (
                <>
                  <input
                    readOnly
                    value={link}
                    onFocus={(e) => e.target.select()}
                  />
                  <button
                    onClick={() =>
                      navigator.clipboard
                        .writeText(link)
                        .then(() => E("Link copied"))
                        .catch(error)
                    }
                  >
                    <Copy size={16} /> Copy 1-hour invite
                  </button>
                </>
              )}
              {groups.map((g) => (
                <button
                  key={g.cart_id}
                  disabled={busy || !!recovery}
                  onClick={() => newGroup(g.cart_id)}
                >
                  {g.host}’s group · {g.cart_id.slice(0, 5)}
                </button>
              ))}
            </div>
          )}
          {modal === "browse" && (
            <BrowseMenus
              user={user}
              cartId={group || user.id}
              revision={cart?.cart_id === (group || user.id) ? cart.revision : undefined}
              shared={!!group && shared}
              refreshCart={refresh}
              search={search}
              setSearch={Q}
              pick={pick}
              disabled={busy || !!recovery}
            />
          )}
        </Modal>
      )}
    </div>
  );
}
type RestaurantMatch = {
  id: string;
  name: string;
  rating: number;
  cuisine: string;
  price: number;
  eta_minutes: number;
  matching_dish_ids: string[];
};

function BrowseMenus({
  user,
  cartId,
  revision,
  shared,
  refreshCart,
  search,
  setSearch,
  pick,
  disabled,
}: {
  user: User;
  cartId: string;
  revision?: number;
  shared: boolean;
  refreshCart: () => void;
  search: string;
  setSearch: (query: string) => void;
  pick: (id: string) => void;
  disabled: boolean;
}) {
  const [retry, setRetry] = useState(0);
  const [result, setResult] = useState<{
    user: User;
    query: string;
    scope: string;
    retry: number;
    state: "loading" | "ready" | "unavailable";
    restaurants: RestaurantMatch[];
    message?: string;
  }>();
  const scope = new URLSearchParams({
    cart_id: cartId,
    shared: String(shared),
    ...(revision === undefined ? {} : { expected_revision: String(revision) }),
  }).toString();
  useEffect(() => {
    let current = true;
    const identity = { user, query: search, scope, retry };
    setResult({ ...identity, state: "loading", restaurants: [] });
    const timer = setTimeout(async () => {
      try {
        const data = await api(
          "restaurants?" + scope + "&query=" + encodeURIComponent(search),
        );
        if (!Array.isArray(data?.restaurants)) throw Error("Invalid search response.");
        if (current)
          setResult({
            ...identity,
            state: "ready",
            restaurants: data.restaurants,
          });
      } catch (err) {
        if (current)
          setResult({
            ...identity,
            state: "unavailable",
            restaurants: [],
            message: err instanceof ApiError && err.code === "UNVERIFIED_ALLERGEN"
              ? err.message : undefined,
          });
      }
    }, 180);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [user, search, scope, retry]);
  // Do not render results for a previous query, even during the debounce.
  const view =
    result?.user === user && result.query === search && result.scope === scope && result.retry === retry
      ? result
      : undefined;
  return (
    <>
      <label className="finder">
        <Search />
        <input
          aria-label="Search dishes or restaurants"
          placeholder="Search dishes or restaurants"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
      </label>
      <p className="fine">
        {cartId === user.id
          ? user.profile.city + " · " + diets[user.profile.diet] + " · Cart and profile filters applied"
          : "Group delivery location · Group cart and dietary filters applied"}
      </p>
      {!view || view.state === "loading" ? (
        <p role="status">Searching menus…</p>
      ) : view.state === "unavailable" ? (
        <div>
          <p role="alert">{view.message || "Search unavailable."}</p>
          <button onClick={() => { refreshCart(); setRetry((n) => n + 1); }}>Retry search</button>
        </div>
      ) : (
        <>
          {!view.restaurants.length && (
            <p>No matching menus. Try another search.</p>
          )}
          {view.restaurants.map((r) => (
            <MenuCard key={r.id} r={r} pick={pick} disabled={disabled} scope={scope} refreshCart={refreshCart} />
          ))}
        </>
      )}
    </>
  );
}

function MenuCard({
  r,
  pick,
  disabled,
  scope,
  refreshCart,
}: {
  r: RestaurantMatch;
  pick: (id: string) => void;
  disabled: boolean;
  scope: string;
  refreshCart: () => void;
}) {
  const [items, set] = useState<Dish[]>([]);
  const [status, setStatus] = useState<
    "idle" | "loading" | "ready" | "unavailable"
  >("idle");
  const inFlight = useRef(false);
  const [message, setMessage] = useState("");
  async function loadMenu() {
    if (inFlight.current || status === "ready") return;
    inFlight.current = true;
    setStatus("loading");
    setMessage("");
    try {
      const data = await api("restaurants/" + r.id + "/menu?" + scope);
      set(
        data.dishes.filter((dish: Dish) =>
          r.matching_dish_ids.includes(dish.id),
        ),
      );
      setStatus("ready");
    } catch (err) {
      set([]);
      if (err instanceof ApiError && err.code === "UNVERIFIED_ALLERGEN")
        setMessage(err.message);
      setStatus("unavailable");
    } finally {
      inFlight.current = false;
    }
  }
  return (
    <details
      className="restaurant"
      onToggle={(e) => {
        if (e.currentTarget.open) void loadMenu();
      }}
    >
      <summary>
        {r.name} <span>★ {r.rating}</span>
        <small>
          {r.cuisine} · from ₹{r.price} · {r.eta_minutes} min
        </small>
      </summary>
      {status === "loading" && <p role="status">Loading menu…</p>}
      {status === "unavailable" && (
        <div>
          <p role="alert">{message || "Menu unavailable"}</p>
          <button onClick={() => { refreshCart(); void loadMenu(); }}>Retry menu</button>
        </div>
      )}
      {status === "ready" && !items.length && (
        <p>No matching dishes in this menu.</p>
      )}
      {items.map((d) => (
        <div key={d.id} className="dish">
          <div>
            <b>{d.name}</b>
            <small>
              {pretty(d.veg_type)} · Spice {d.spice_level} ·{" "}
              {d.allergens.join(", ") || "No listed allergens"}
            </small>
          </div>
          <button
            aria-label={`Add ${d.name}, ₹${d.price}`}
            disabled={disabled}
            onClick={() => pick(d.id)}
          >
            ₹{d.price}
            <Plus />
          </button>
        </div>
      ))}
    </details>
  );
}
createRoot(document.getElementById("root")!).render(<App />);

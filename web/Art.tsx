// Original vector illustrations. No remote artwork or tracking pixels.
export function Genie({ size = 90 }: { size?: number }) {
  return (
    <svg width={size} height={size * 0.85} viewBox="0 0 126 106" aria-hidden>
      <ellipse cx="65" cy="94" rx="40" ry="5" fill="#f5d0a6" opacity=".55" />
      <g fill="none" stroke="#fe622b" strokeWidth="3" strokeLinecap="round">
        <path d="M12 32l-6-4m13-4-2-8m86 8 5-7M64 8q-5 5-1 11" />
        <path
          fill="#fecd39"
          stroke="none"
          d="M110 36q1 11 11 12-10 2-11 13-3-11-12-13 10-1 12-12M16 69q1 8 8 10-7 2-8 9-2-7-9-9 7-2 9-10"
        />
      </g>
      <path
        fill="#ff6932"
        d="M63 16C48 16 45 28 33 37 5 57 19 92 61 92s57-34 32-55C83 29 77 16 63 16Z"
      />
      <path
        d="M61 22Q43 27 42 41m23-19q10 4 12 15m-15-15q-5 6-5 12"
        stroke="#ffa777"
        strokeWidth="4.5"
        strokeLinecap="round"
        fill="none"
      />
      <g stroke="#40210d" strokeWidth="4" fill="none" strokeLinecap="round">
        <path d="M45 51v6m28-2q5-6 10-1m-29 9q8 11 16-1" />
      </g>
      <g fill="#ffad82">
        <ellipse cx="40" cy="62" rx="6" ry="3" />
        <ellipse cx="86" cy="61" rx="6" ry="3" />
      </g>
    </svg>
  );
}
export function Bag() {
  return (
    <svg width="120" viewBox="0 0 140 126" aria-hidden>
      <ellipse cx="72" cy="112" rx="47" ry="5" fill="#efe8dc" />
      <g strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round">
        <path d="M39 50Q31 9 50 7t19 45" stroke="#c69b65" fill="none" />
        <path
          d="M49 42Q34 34 26 30q-8-6-14 0Q11 48 49 58"
          fill="#75a266"
          stroke="#558447"
        />
        <path
          d="M78 45 98 11q5-8 12-4t3 14L93 58"
          stroke="#df863c"
          fill="#ffbb68"
        />
        <path d="m95 18 6 4m-12 6 6 4m-11 6 5 4" stroke="#dc8036" />
        <path
          d="m33 45 15 4 12-5 12 5 13-5 15 4 10-3-4 62-22 5-51-6z"
          fill="#ffdc9f"
          stroke="#c29054"
        />
        <path d="m85 45-1 65 21-4 4-60-9 3z" fill="#edac60" />
        <path
          d="m85 45-1 65m0 0 10-10 2-29m-2 29 10 5M49 48Q49 19 65 19t18 28"
          stroke="#bf8645"
          fill="none"
        />
        <path d="M51 71v3m19-3v3M56 80q5 5 9 0" stroke="#6e451f" fill="none" />
        <path d="M19 58v11m-5-6h10m96 4v12m-6-6h12M75 6l1 4" stroke="#f77b43" />
      </g>
    </svg>
  );
}
export function Plate({ kind }: { kind: number }) {
  return (
    <svg width="66" height="60" viewBox="0 0 82 74" aria-hidden>
      {kind === 0 ? (
        <g transform="rotate(-14 40 40)">
          <ellipse
            cx="44"
            cy="49"
            rx="30"
            ry="15"
            fill="#f1ad55"
            opacity=".4"
          />
          <path d="M10 36q4 28 31 28t32-28" fill="#ef6530" />
          <ellipse cx="41" cy="35" rx="32" ry="15" fill="#b84116" />
          <g fill="#fff5dd">
            <ellipse cx="41" cy="34" rx="29" ry="12" />
            <circle cx="27" cy="28" r="10" />
            <circle cx="41" cy="24" r="13" />
            <circle cx="54" cy="29" r="10" />
          </g>
          {[22, 29, 36, 43, 50, 57].map((x, i) => (
            <g
              key={i}
              transform={
                "translate(" +
                x +
                " " +
                (i % 2 ? 33 : 26) +
                ") rotate(" +
                i * 41 +
                ")"
              }
            >
              <rect width="8" height="5" rx="2" fill="#e89b30" />
              <circle cy="6" r="3" fill={i % 2 ? "#599153" : "#ec502a"} />
            </g>
          ))}
          <path
            d="m50 22 24-14m-21 17 25-8"
            fill="none"
            stroke="#55371e"
            strokeWidth="3"
            strokeLinecap="round"
          />
        </g>
      ) : kind === 1 ? (
        <g transform="rotate(-13 40 37)">
          <path
            d="M66 61Q31 66 23 40C15 15 36 9 45 24Q45 52 66 61"
            fill="#ef4534"
          />
          <path
            d="M32 23q-4 16 13 28"
            fill="none"
            stroke="#ff9770"
            strokeWidth="4"
            strokeLinecap="round"
          />
          <path
            d="M22 30Q24 6 43 16L49 9"
            fill="#428349"
            stroke="#42723b"
            strokeWidth="5"
          />
          <g fill="#ffb220">
            <path d="M60 19q0 10 9 10-9 1-9 11-1-10-10-11 9 0 10-10M17 42q0 7 7 8-7 0-7 7-1-7-7-7 6-1 7-8" />
          </g>
        </g>
      ) : kind === 2 ? (
        <g transform="rotate(13 40 35)">
          <path
            d="M34 49Q1 44 14 15q33 4 20 34M40 58Q27 9 72 11q0 39-32 47"
            fill="#5e9c45"
          />
          <path d="M41 56Q33 30 67 15q2 28-26 41" fill="#9ac953" />
          <path
            d="M40 66 21 26m17 31 21-28"
            fill="none"
            stroke="#316438"
            strokeWidth="3"
            strokeLinecap="round"
          />
        </g>
      ) : (
        <g transform="rotate(12 40 40)">
          <rect x="15" y="20" width="55" height="43" rx="10" fill="#8063b9" />
          <path d="M16 36h52v15H16z" fill="#cfb9fb" />
          <circle cx="54" cy="43" r="4" fill="#69499e" />
          <circle cx="32" cy="22" r="15" fill="#ffbd44" />
          <text x="26" y="29" fontSize="20" fill="#9c5312" fontWeight="bold">
            ₹
          </text>
        </g>
      )}
    </svg>
  );
}

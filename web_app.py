"""
기후 분석·예측 AI - 웹 버전 (Streamlit)
- 계산(2~6단계)과 AI(7~8단계) 함수는 climate_ai.py 것을 그대로 쓴다.
- 이 파일은 '화면'만 담당한다. 순서도는 콘솔 버전과 같다.
- 화면 구성: 위쪽 제목 + 온난화 줄무늬 + 메뉴 3개 (지역 분석 / 전국 지도 / 계절 비교)

내 컴퓨터에서 실행:  py -m streamlit run web_app.py
"""

import os
import re
import pandas as pd
import altair as alt
import pydeck as pdk
import streamlit as st
from google import genai
from google.genai import types, errors

from climate_ai import (END_YEAR, MODEL, SYSTEM_PROMPT, PERIODS, SEASONS, SAVED, MAP_CITIES,
                        simulate, predict, trend_of, period_label,
                        result_text, explain, check_new_request)

st.set_page_config(page_title="기후 분석·예측 AI", layout="wide")

RISK_RULE = {"주의": "상승폭 1℃ 미만", "경고": "상승폭 1~2℃", "위험": "상승폭 2℃ 이상"}
PERIOD_COLOR = {"연평균": "#a9b8bd", "봄": "#93b27a", "여름": "#d8ad4f", "가을": "#b3906c", "겨울": "#7ea6c9"}
TREND_COLOR = "#e5674a"    # 추세선·예측값
FIRST_REQUEST = "이 결과로 미래 기후가 어떻게 될지, 그리고 우리가 할 수 있는 예방 방법을 설명해 줘."
PAGES = [("analysis", "지역 분석"), ("map", "전국 지도"), ("season", "계절 비교")]   # (이름, 메뉴 글자)

# ---------------- 화면 꾸미기 (CSS) ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea,
[data-testid="stMetric"] { font-family: 'IBM Plex Sans KR', 'Malgun Gothic', sans-serif; }
.stApp h1, .stApp h2, .stApp h3 { font-family: inherit; letter-spacing:-.02em; word-break:keep-all; }
.stApp p, .stApp li { word-break:keep-all; }
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1200px; padding-top:3.2rem; }

/* 맨 위: 왼쪽 큰 제목, 오른쪽 소개 */
.top { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:1rem 3rem; }
.top h1 { font-size:clamp(2.2rem, 5vw, 3.4rem); font-weight:700; line-height:1.1; padding:0; margin:0; }
.top p  { max-width:27rem; margin:0; color:#aebbbf; line-height:1.7; }

/* 온난화 줄무늬: 한 줄이 한 해 */
.stripes { display:flex; height:112px; margin-top:1.6rem; }
.stripes i { flex:1; margin-right:-1px; }   /* 줄 사이 틈이 안 보이게 1px 겹치기 */
.stripes-note { display:flex; justify-content:space-between; gap:1rem; margin:.5rem 0 1rem;
                font-size:.82rem; color:#93a2a7; }

/* 메뉴: 고른 것만 밑줄 */
.st-key-menu { border-bottom:1px solid #34434b; margin-bottom:1rem; }
.st-key-menu button { background:none; border:0; border-radius:0; border-bottom:3px solid transparent;
                      padding:.6rem .1rem; margin-right:1.2rem; color:#93a2a7; }
.st-key-menu button p { font-size:1.08rem; font-weight:600; }
.st-key-menu button:hover { color:#eef1ee; background:none; }
.st-key-menu [class*="_on"] button { color:#eef1ee; border-bottom-color:#e5674a; }

[data-testid="stMetricValue"] { font-weight:600; font-variant-numeric:tabular-nums; }
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] > div { background:none; padding-left:0; }
[data-testid^="stChatMessageAvatar"] { display:none; }   /* 로봇·사람 얼굴 그림 숨기기 */
</style>
""", unsafe_allow_html=True)


# ---------------- 도움 함수 ----------------
def get_secret(name):
    """웹 서버 설정(Secrets)이나 환경변수에서 값 읽기. 키는 코드에 쓰지 않는다."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:          # 내 컴퓨터처럼 secrets 설정 파일이 없을 때
        pass
    return os.environ.get(name)


def show_text(text):
    """AI 글 보여 주기. '**+0.29℃**씩'처럼 굵은 글씨 바로 뒤에 한글이 붙으면
    별표가 그대로 보이는 문제가 있어서, 굵은 글씨를 HTML <b>로 바꿔서 보여 준다."""
    text = text.replace("<", "&lt;")                     # AI 글 속 HTML은 글자로만 보이게
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    st.markdown(text, unsafe_allow_html=True)


def draw_stripes():
    """온난화 줄무늬: 해마다 전국 도시 평균기온이 전체 평균보다 낮으면 파랑, 높으면 빨강"""
    by_year = {}
    for d in SAVED.values():
        for y, t in zip(d["연평균"]["years"], d["연평균"]["avgs"]):
            by_year.setdefault(y, []).append(t)
    if not by_year:
        return
    temps = {y: sum(v) / len(v) for y, v in sorted(by_year.items())}
    mean = sum(temps.values()) / len(temps)
    biggest = max(abs(t - mean) for t in temps.values())

    middle, cold, hot = (226, 224, 214), (38, 92, 140), (184, 44, 34)
    bars = ""
    for y, t in temps.items():
        end = hot if t > mean else cold
        k = abs(t - mean) / biggest                          # 0 = 평균과 같음, 1 = 가장 큰 차이
        rgb = ",".join(str(round(m + (e - m) * k)) for m, e in zip(middle, end))
        bars += f'<i style="background:rgb({rgb})" title="{y}년 {t:.1f}℃ (평균보다 {t - mean:+.1f}℃)"></i>'
    years = list(temps)
    st.markdown(f'<div class="stripes">{bars}</div><div class="stripes-note"><span>{years[0]}</span>'
                f'<span>한 줄이 한 해예요. 전국 {len(SAVED)}개 도시 기온이 {len(temps)}년 평균보다 낮으면 파랑, 높으면 빨강</span>'
                f'<span>{years[-1]}</span></div>', unsafe_allow_html=True)


def style_chart(chart):
    """그래프 글꼴·격자 모양을 화면과 맞추기"""
    return (chart.configure(font="IBM Plex Sans KR, Malgun Gothic, sans-serif", background="transparent")
            .configure_axis(gridColor="#2b3941", domainColor="#4a5a62", tickColor="#4a5a62",
                            labelColor="#aebbbf", titleColor="#aebbbf", titleFontWeight="normal")
            .configure_axisX(grid=False)
            .configure_legend(labelColor="#d5dcda")
            .configure_view(strokeWidth=0))


def open_page(pid):
    st.session_state.page = pid


def ask_ai_once(client, request):
    """대화 기록 없이 AI에게 한 번 물어보기 (지도·계절 해설용)"""
    try:
        response = client.models.generate_content(
            model=MODEL, contents=request,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT))
        return response.text
    except errors.APIError as e:
        return f"(AI 해설을 받지 못했습니다. 오류: {e})"


@st.cache_data(show_spinner=False)
def cached_simulate(city, year, period):
    """같은 지역·연도·계절은 다시 계산하지 않고 저장해 둔 결과를 쓴다."""
    result, error = simulate(city, year, period)
    if error:
        raise ValueError(error)  # 실패한 결과는 저장하지 않도록 오류로 알림
    return result


def draw_chart(r, height=320):
    """실제 기온 + 추세선 + 예측 지점 그래프"""
    years = list(range(r["first_year"], r["target_year"] + 1))
    actual = dict(zip(r["years"], r["avgs"]))
    label = f"실제 {period_label(r['period'])}"
    rows = [{"year": y, "temp": actual[y], "kind": label} for y in years if y in actual]
    rows += [{"year": y, "temp": predict(r["a"], r["b"], y), "kind": "추세선(예측)"} for y in years]
    lines = alt.Chart(pd.DataFrame(rows)).mark_line().encode(
        x=alt.X("year:Q", title="연도", axis=alt.Axis(format="d")),
        y=alt.Y("temp:Q", title="기온(℃)", scale=alt.Scale(zero=False)),  # 0℃부터 시작하지 않게
        color=alt.Color("kind:N", title=None, legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(domain=[label, "추세선(예측)"],
                                        range=[PERIOD_COLOR[r["period"]], TREND_COLOR])),
        strokeDash=alt.StrokeDash("kind:N", legend=None,
                                  scale=alt.Scale(domain=[label, "추세선(예측)"], range=[[1, 0], [6, 4]])),
    )
    point = alt.Chart(pd.DataFrame([{"year": r["target_year"], "temp": r["future_temp"]}])).mark_point(
        size=110, filled=True, opacity=1, color=TREND_COLOR,
    ).encode(x="year:Q", y="temp:Q", tooltip=[alt.Tooltip("temp:Q", title="예측 기온", format=".2f")])
    st.altair_chart(style_chart((lines + point).properties(height=height)), use_container_width=True, theme=None)


# ---------------- 페이지 1: 지역 분석·AI 대화 (순서도 1~8단계) ----------------
def page_analysis(client):
    with st.form("input"):                                   # 1단계: 입력
        c1, c2, c3 = st.columns([1, 1, 2])
        city = c1.text_input("지역", value="서울")
        year = c2.number_input("예측할 미래 연도", min_value=END_YEAR + 1, max_value=2200,
                               value=2050, step=1)
        period = c3.radio("기온 종류", PERIODS, horizontal=True)
        submitted = st.form_submit_button("분석 시작", type="primary")

    if submitted:
        with st.spinner("데이터를 불러와 계산하는 중..."):
            try:
                result = cached_simulate(city.strip(), int(year), period)   # 2~6단계
            except ValueError as e:
                st.error(str(e))
                return
        st.session_state.result = result
        st.session_state.chat = client.chats.create(              # 새 대화 시작
            model=MODEL, config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT))
        with st.spinner("AI가 결과를 해설하는 중..."):
            answer = explain(st.session_state.chat,                # 7단계
                             result_text(result) + "\n\n" + FIRST_REQUEST)
        st.session_state.messages = [{"role": "assistant", "content": answer}]

    r = st.session_state.result
    if r is None:
        st.caption("지역과 연도를 고르고 분석 시작을 누르면 여기에 그래프와 해설이 나와요.")
        return

    left, right = st.columns([1.15, 1], gap="large")
    with left:                                               # 결과: 숫자 + 그래프
        with st.container():
            st.subheader(f"{r['place']}의 {r['target_year']}년 {period_label(r['period'])}")
            m1, m2, m3 = st.columns(3)
            m1.metric(f"과거 변화 ({r['first_year']}~{r['last_year']})", f"{r['past_change']:+.2f}℃")
            m2.metric(f"{r['target_year']}년 예상", f"{r['future_temp']:.2f}℃",
                      f"{r['rise']:+.2f}℃ (현재 대비)", delta_color="inverse")
            m3.metric("위험도", r["risk"], RISK_RULE[r["risk"]],
                      delta_color="off", delta_arrow="off")
            draw_chart(r)
            st.caption("과거 추세를 직선(최소제곱법)으로 늘려 계산한 값이라 실제 미래와 다를 수 있어요. "
                       "위험도는 상승폭 1℃ 미만 주의, 1~2℃ 경고, 2℃ 이상 위험으로 나눠요.")

    with right:                                              # 7~8단계: AI 해설 + 대화
        with st.container():
            st.subheader("AI 기후 해설가")
            box = st.container(height=470, autoscroll=True)   # 새 답이 오면 아래로 자동 스크롤
            with box:
                for m in st.session_state.messages:
                    with st.chat_message(m["role"]):
                        show_text(m["content"])
            question = st.chat_input("예: 그럼 2080년 부산은? / 여름은? / 왜 더워져?")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        message = question
        with st.spinner("답을 쓰는 중..."):
            new = check_new_request(client, question, r)          # 새 지역·연도·계절 질문?
            if new is not None:                                   # 예 -> 2~6단계 다시
                try:
                    new_result = cached_simulate(*new)
                    st.session_state.result = new_result
                    message = question + "\n\n" + result_text(new_result)
                    note = (f"**{new_result['place']} {new_result['target_year']}년 "
                            f"{period_label(new_result['period'])}**으로 새로 계산했어요. 그래프가 바뀌었어요.")
                except ValueError as e:
                    note = str(e)
                st.session_state.messages.append({"role": "assistant", "content": note})
            answer = explain(st.session_state.chat, message)      # 7단계
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()   # 바뀐 결과와 그래프로 화면 다시 그리기


# ---------------- 페이지 2: 전국 지도 ----------------
def page_map(client):
    st.caption(f"전국 {len(SAVED)}개 도시의 1980~2025년 기온을 같은 방법(선형회귀)으로 계산해 비교했어요.")
    if not SAVED:
        st.error("저장된 도시 데이터가 없어요. 먼저 `py make_data.py`를 실행해 주세요.")
        return

    c1, c2 = st.columns(2)
    period = c1.radio("기온 종류", PERIODS, horizontal=True, key="map_period")
    choice = c2.radio("무엇을 볼까요?", ["10년당 상승폭", "과거 변화 (1980~2025)"], horizontal=True)
    col = "per_decade" if choice == "10년당 상승폭" else "past_change"

    rows = []
    for name, d in SAVED.items():                            # 도시마다 4단계 계산
        t = trend_of(d[period]["years"], d[period]["avgs"])
        rows.append({"name": name, "lat": d["lat"], "lon": d["lon"], **t})
    df = pd.DataFrame(rows)

    low, high = df[col].min(), df[col].max()
    def color(v):                                            # 값이 클수록 진한 빨강
        t = (v - low) / (high - low) if high > low else 0.5
        return [int(236 - 46 * t), int(205 - 160 * t), int(170 - 136 * t), 240]
    df["color"] = df[col].apply(color)
    df["label"] = df.apply(lambda row: f"{row['name']} {row[col]:+.2f}℃", axis=1)

    left, right = st.columns([1.3, 1], gap="large")
    with left:
        circles = pdk.Layer("ScatterplotLayer", df, get_position=["lon", "lat"],
                            get_fill_color="color", get_radius=15000, pickable=True)
        labels = pdk.Layer("TextLayer", df, get_position=["lon", "lat"], get_text="label",
                           get_size=13, get_color=[255, 255, 255], get_pixel_offset=[0, -22],
                           # 지도에 쓸 글자 목록 (한글). 따옴표로 감싸야 pydeck이 글자 그대로 보낸다.
                           character_set='"' + "".join(sorted(set("".join(df["label"])))) + '"',
                           background=True, get_background_color=[18, 27, 32, 200])
        view = pdk.ViewState(latitude=35.9, longitude=127.8, zoom=5.8)
        st.pydeck_chart(pdk.Deck(layers=[circles, labels], initial_view_state=view, map_style="dark"))
    with right:
        ranked = df.sort_values(col, ascending=False)
        bars = alt.Chart(ranked).mark_bar(color=TREND_COLOR, height=14).encode(
            x=alt.X(f"{col}:Q", title=f"{choice} (℃)"),
            y=alt.Y("name:N", title=None, sort=None, axis=alt.Axis(labelOverlap=False)),
            tooltip=["name", alt.Tooltip(f"{col}:Q", format="+.2f")],
        ).properties(height=480)
        st.altair_chart(style_chart(bars), use_container_width=True, theme=None)
        top, bottom = ranked.iloc[0], ranked.iloc[-1]
        st.markdown(f"{period_label(period)}은 {top['name']}({top[col]:+.2f}℃)에서 가장 많이, "
                    f"{bottom['name']}({bottom[col]:+.2f}℃)에서 가장 적게 올랐어요.")

    if st.button("이 지도 해설 보기"):              # 숫자는 파이썬 계산만 보냄
        table = "\n".join(f"- {row['name']}: 10년당 {row['per_decade']:+.2f}℃, "
                          f"1980~2025 변화 {row['past_change']:+.2f}℃" for _, row in ranked.iterrows())
        request = (f"[분석 결과: 전국 도시별 {period_label(period)} 추세]\n{table}\n\n"
                   "어떤 지역이 빨리 더워지고 있는지, 왜 그런지 과학 원리로 설명하고 예방 방법도 알려 줘.")
        with st.spinner("AI가 지도를 해설하는 중..."):
            st.session_state.map_answer = ask_ai_once(client, request)
    if st.session_state.get("map_answer"):
        with st.container(border=True):
            with st.chat_message("assistant"):
                show_text(st.session_state.map_answer)


# ---------------- 페이지 3: 계절 비교 ----------------
def page_season(client):
    st.caption("같은 도시라도 계절마다 따뜻해지는 속도가 달라요. 겨울은 12월과 다음 해 1·2월을 묶어 계산했어요.")
    if not SAVED:
        st.error("저장된 도시 데이터가 없어요. 먼저 `py make_data.py`를 실행해 주세요.")
        return

    city = st.selectbox("도시", list(SAVED.keys()))
    d = SAVED[city]
    seasons = list(SEASONS)
    trends = {p: trend_of(d[p]["years"], d[p]["avgs"]) for p in seasons}   # 계절마다 4단계

    m = st.columns(4)
    for col, p in zip(m, seasons):
        col.metric(f"{p}, 10년마다", f"{trends[p]['per_decade']:+.2f}℃",
                   f"과거 변화 {trends[p]['past_change']:+.2f}℃", delta_color="inverse")

    grid = st.columns(2)
    for i, p in enumerate(seasons):                         # 계절별 작은 그래프 4개
        with grid[i % 2]:
            with st.container():
                st.markdown(f"**{p} 평균기온**")
                r, _ = simulate(city, END_YEAR + 25, p)     # 2050년까지 추세선 연장
                draw_chart(r, height=220)

    fastest = max(seasons, key=lambda p: trends[p]["per_decade"])
    st.markdown(f"{city}에서 가장 빨리 따뜻해지는 계절은 **{fastest}**이에요. "
                f"10년마다 {trends[fastest]['per_decade']:+.2f}℃씩 변했어요.")

    if st.button("계절 차이 해설 보기"):
        table = "\n".join(f"- {p}: 10년당 {trends[p]['per_decade']:+.2f}℃, "
                          f"1980~2025 변화 {trends[p]['past_change']:+.2f}℃" for p in seasons)
        request = (f"[분석 결과: {city}의 계절별 평균기온 추세]\n{table}\n\n"
                   "계절마다 따뜻해지는 속도가 왜 다른지 과학 원리로 설명하고, 계절별 예방 방법도 알려 줘.")
        with st.spinner("AI가 계절 차이를 해설하는 중..."):
            st.session_state.season_answer = (city, ask_ai_once(client, request))
    saved_answer = st.session_state.get("season_answer")
    if saved_answer and saved_answer[0] == city:
        with st.container(border=True):
            with st.chat_message("assistant"):
                show_text(saved_answer[1])


# ---------------- 맨 위: 제목 + 줄무늬 + 메뉴 ----------------
if "page" not in st.session_state:
    st.session_state.page = "analysis"
    st.session_state.result = None    # 지금 보고 있는 분석 결과
    st.session_state.messages = []    # 화면에 보여 줄 대화

st.markdown("""
<div class="top">
  <h1>기후 분석·예측 AI</h1>
  <p>1980년부터 2025년까지 우리 지역의 기온이 얼마나 변했는지 보고, 앞으로의 기온을 계산해 봅니다.</p>
</div>""", unsafe_allow_html=True)
draw_stripes()

with st.container(key="menu", horizontal=True, gap=None):
    for pid, name in PAGES:
        on = "_on" if st.session_state.page == pid else ""
        with st.container(key=f"tab_{pid}{on}", width="content"):
            st.button(name, key=f"open_{pid}", on_click=open_page, args=(pid,))

# ---------------- 비밀번호 (모르는 사람이 무료 사용량을 쓰지 못하게) ----------------
password = get_secret("APP_PASSWORD")
if password and not st.session_state.get("unlocked"):
    entered = st.text_input("비밀번호를 입력하세요", type="password")
    if entered == password:
        st.session_state.unlocked = True
        st.rerun()
    elif entered:
        st.error("비밀번호가 틀렸어요.")
    st.stop()

api_key = get_secret("GEMINI_API_KEY")
if not api_key:
    st.error("GEMINI_API_KEY가 설정되지 않았습니다. 관리자에게 알려 주세요.")
    st.stop()
if "client" not in st.session_state:
    st.session_state.client = genai.Client(api_key=api_key)
client = st.session_state.client

if st.session_state.page == "analysis":
    page_analysis(client)
elif st.session_state.page == "map":
    page_map(client)
else:
    page_season(client)

st.divider()
st.caption("소프트웨어 수업 프로젝트 '기후분석과 예방'. 기온 자료는 Open-Meteo 재분석 자료이고, "
           "숫자는 모두 파이썬으로 계산했어요. 해설 글은 Google Gemini가 써요.")

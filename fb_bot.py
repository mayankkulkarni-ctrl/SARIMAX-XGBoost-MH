from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
import requests, os
from typing import Dict, Any, List

# ================= CONFIG =================
API_BASE = os.getenv("PREDICTION_API", "http://127.0.0.1:8000")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

app = FastAPI(title="FarmBazaar Agriculture Bot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================= STATE =================
USER_STATE: Dict[str, Dict[str, Any]] = {}

LANG_MAP = {"1": "en", "2": "hi", "3": "mr"}
ROLE_MAP = {"1": "farmer", "2": "trader", "3": "buyer"}

# ================= TEXT =================
TEXT = {
    "en": {
        "lang": "Choose language:\n1. English\n2. हिन्दी\n3. मराठी",
        "role": "Who are you?\n1. Farmer\n2. Trader / Seller\n3. Buyer",
        "district": "Enter district name:",
        "mandi": "Select mandi from the list:",
        "menu": (
            "Menu:\n"
            "1. Tomorrow Price (Onion)\n"
            "2. Mandi Insights\n"
            "3. Agriculture Advisory\n"
            "4. Change Language"
        ),
        "ask_ai": "Enter your agriculture question or type 'back'",
        "no_data": "No data available.",
        "invalid": "Invalid input. Please choose correctly."
    },
    "hi": {
        "lang": "भाषा चुनें:\n1. English\n2. हिन्दी\n3. मराठी",
        "role": "आप कौन हैं?\n1. किसान\n2. व्यापारी\n3. खरीदार",
        "district": "जिले का नाम दर्ज करें:",
        "mandi": "सूची से मंडी चुनें:",
        "menu": (
            "मेन्यू:\n"
            "1. कल का भाव (प्याज)\n"
            "2. बाजार विश्लेषण\n"
            "3. कृषि सलाह\n"
            "4. भाषा बदलें"
        ),
        "ask_ai": "कृषि प्रश्न लिखें या 'back' टाइप करें",
        "no_data": "डेटा उपलब्ध नहीं है।",
        "invalid": "गलत इनपुट।"
    },
    "mr": {
        "lang": "भाषा निवडा:\n1. English\n2. हिन्दी\n3. मराठी",
        "role": "आपण कोण आहात?\n1. शेतकरी\n2. व्यापारी\n3. खरेदीदार",
        "district": "जिल्ह्याचे नाव टाका:",
        "mandi": "यादीतून बाजार निवडा:",
        "menu": (
            "मेन्यू:\n"
            "1. उद्याचा भाव (कांदा)\n"
            "2. बाजार माहिती\n"
            "3. कृषी सल्ला\n"
            "4. भाषा बदला"
        ),
        "ask_ai": "शेतीविषयक प्रश्न लिहा किंवा 'back' टाइप करा",
        "no_data": "डेटा उपलब्ध नाही.",
        "invalid": "चुकीचा इनपुट."
    }
}

# ================= MESSAGE LABELS (MULTILINGUAL FIX) =================
LABELS = {
    "en": {
        "forecast": "🧅 Onion – Tomorrow Price Forecast",
        "predicted": "💰 Predicted Price",
        "grades": "📦 Grade-wise Prices",
        "range": "📊 Price Range",
        "min": "Min",
        "max": "Max",
        "avg": "Avg",
        "weather": "🌦 Weather",
        "tip": "💡 Expert Tip",
        "note": "ℹ️ Prediction based on Onion price forecasting model."
    },
    "hi": {
        "forecast": "🧅 प्याज – कल का भाव अनुमान",
        "predicted": "💰 अनुमानित भाव",
        "grades": "📦 ग्रेड अनुसार भाव",
        "range": "📊 भाव सीमा",
        "min": "न्यूनतम",
        "max": "अधिकतम",
        "avg": "औसत",
        "weather": "🌦 मौसम",
        "tip": "💡 विशेषज्ञ सलाह",
        "note": "ℹ️ यह अनुमान प्याज मूल्य पूर्वानुमान मॉडल पर आधारित है।"
    },
    "mr": {
        "forecast": "🧅 कांदा – उद्याचा भाव अंदाज",
        "predicted": "💰 अंदाजे भाव",
        "grades": "📦 दर्जानुसार भाव",
        "range": "📊 भाव मर्यादा",
        "min": "किमान",
        "max": "कमाल",
        "avg": "सरासरी",
        "weather": "🌦 हवामान",
        "tip": "💡 तज्ञ सल्ला",
        "note": "ℹ️ हा अंदाज कांदा दर पूर्वानुमान मॉडेलवर आधारित आहे."
    }
}

# ================= MODELS =================
class ChatRequest(BaseModel):
    user_id: str
    message: str

# ================= HELPERS =================
def normalize(msg: str) -> str:
    return msg.strip().lower()

def clean_market_name(market: str) -> str:
    if "(" in market:
        return market.split("(")[0].strip()
    return market.strip()

def get_state(uid: str) -> Dict[str, Any]:
    if uid not in USER_STATE:
        USER_STATE[uid] = {
            "step": "LANG",
            "lang": "en",
            "role": None,
            "district": None,
            "mandi": None,
            "mandis": []
        }
    return USER_STATE[uid]

# ================= DATA =================
def get_mandis_by_district(district: str) -> List[str]:
    try:
        r = requests.get(f"{API_BASE}/api/v1/mandi/available", timeout=6).json()
        return sorted(
            m["market"]
            for m in r.get("mandis", [])
            if m["district"].lower() == district.lower()
        )
    except:
        return []

def fetch_prediction(district: str, mandi: str) -> Dict[str, Any]:
    try:
        kg = requests.get(
            f"{API_BASE}/api/v1/mandi/kg",
            params={"district": district.title(), "market": mandi, "days": 1},
            timeout=6
        ).json()

        if not kg.get("data"):
            return {"error": True}

        row = kg["data"][0]

        weather = requests.get(
            f"{API_BASE}/api/v1/mandi/weather",
            params={
                "district": district.title(),
                "market": clean_market_name(mandi)
            },
            timeout=5
        ).json()

        w = weather.get("weather", {})

        weather_text = (
            f"{w.get('temperature_c')}°C, "
            f"Humidity {w.get('humidity_pct')}%, "
            f"Wind {w.get('wind_kmph')} km/h"
        )

        return {
            "price": row["pred_price_kg"],
            "min": row["min_kg"],
            "max": row["max_kg"],
            "avg": row["avg_kg"],
            "day": row.get("daily_change_%", 0),
            "week": row.get("weekly_change_%", 0),
            "weather": weather_text
        }
    except:
        return {"error": True}

def fetch_tomorrow_grades(district: str, mandi: str) -> Dict[str, float]:
    try:
        r = requests.get(
            f"{API_BASE}/api/v1/mandi/grades",
            params={
                "district": district.title(),
                "market": mandi,
                "days": 7
            },
            timeout=6
        ).json()

        g = r.get("grades", [])[0]

        return {
            "Gola": g.get("Gola"),
            "Gola_AB": g.get("Gola_AB"),
            "Golti": g.get("Golti"),
            "Khad_Jhopla": g.get("Khad_Jhopla")
        }
    except:
        return {}

# ================= AI =================
def agri_llm(context: str, mandi: str, lang: str) -> str:
    if not client:
        return "AI unavailable"

    lang_hint = {
        "en": "Respond in English.",
        "hi": "हिंदी में उत्तर दें।",
        "mr": "मराठीत उत्तर द्या."
    }

    r = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an Indian agriculture expert. "
                    "Give ONE short, practical advice. "
                    + lang_hint.get(lang, "")
                )
            },
            {"role": "user", "content": f"Mandi: {mandi}\n{context}"}
        ],
        temperature=0.2
    )
    return r.choices[0].message.content.strip()

def role_based_tip(role: str, context: str, mandi: str, lang: str) -> str:
    role_prompt = {
        "farmer": "Give advice ONLY for a farmer about selling, holding, or storage.",
        "trader": "Give advice ONLY for a trader about margins, timing, and bulk deals.",
        "buyer": "Give advice ONLY for a buyer about purchasing strategy."
    }
    return agri_llm(role_prompt[role] + " " + context, mandi, lang)

# ================= CHAT =================
@app.post("/chat")
def chat(req: ChatRequest):
    st = get_state(req.user_id)
    msg_raw = req.message
    msg = normalize(msg_raw)

    # GREETING HANDLER 
    if msg in ["hi", "hello", "hey", "namaskar", "नमस्कार"]:
        if st["step"] == "LANG":
            return {"reply": TEXT["en"]["lang"]}


    # LANGUAGE
    if st["step"] == "LANG":
        if msg not in LANG_MAP:
            return {"reply": TEXT["en"]["lang"]}
        st["lang"] = LANG_MAP[msg]
        st["step"] = "ROLE"
        return {"reply": TEXT[st["lang"]]["role"]}

    t = TEXT[st["lang"]]
    labels = LABELS[st["lang"]]

    # ROLE
    if st["step"] == "ROLE":
        if msg not in ROLE_MAP:
            return {"reply": t["role"]}
        st["role"] = ROLE_MAP[msg]
        st["step"] = "DISTRICT"
        return {"reply": t["district"]}

    # DISTRICT
    if st["step"] == "DISTRICT":
        mandis = get_mandis_by_district(msg_raw)
        if not mandis:
            return {"reply": t["no_data"]}
        st["district"] = msg_raw
        st["mandis"] = mandis
        st["step"] = "MANDI"
        return {"reply": "\n".join(mandis) + "\n\n" + t["mandi"]}

    # MANDI
    if st["step"] == "MANDI":
        if msg_raw not in st["mandis"]:
            return {"reply": t["invalid"]}
        st["mandi"] = msg_raw
        st["step"] = "MENU"
        return {"reply": t["menu"]}

    # MENU
    if st["step"] == "MENU":

        if msg == "4":
            USER_STATE.pop(req.user_id, None)
            return {"reply": TEXT["en"]["lang"]}

        if msg == "3":
            st["step"] = "AI"
            return {"reply": t["ask_ai"]}

        data = fetch_prediction(st["district"], st["mandi"])
        if data.get("error"):
            return {"reply": t["no_data"]}

        if msg == "1":
            grades = fetch_tomorrow_grades(st["district"], st["mandi"])

            tip = role_based_tip(
                st["role"],
                f"Predicted price {data['price']} Weather {data['weather']}",
                st["mandi"],
                st["lang"]
            )

            return {
                "reply":
                f"{labels['forecast']}\n"
                f"📍 {st['district']} | {st['mandi']}\n\n"
                f"{labels['predicted']}: ₹{data['price']}/kg\n\n"
                f"{labels['grades']}:\n"
                f"• Gola: ₹{grades.get('Gola')}/kg\n"
                f"• Gola AB: ₹{grades.get('Gola_AB')}/kg\n"
                f"• Golti: ₹{grades.get('Golti')}/kg\n"
                f"• Khad Jhopla: ₹{grades.get('Khad_Jhopla')}/kg\n\n"
                f"{labels['range']}:\n"
                f"• {labels['min']}: ₹{data['min']}/kg\n"
                f"• {labels['max']}: ₹{data['max']}/kg\n"
                f"• {labels['avg']}: ₹{data['avg']}/kg\n\n"
                f"{labels['weather']}:\n{data['weather']}\n\n"
                f"{labels['tip']}:\n{tip}\n\n"
                f"{labels['note']}\n\n"
                f"{t['menu']}"
            }

        if msg == "2":
            return {
                "reply":
                f"🧅 Onion – Mandi Insights\n\n"
                f"Daily: {'📈' if data['day'] > 0 else '📉'} {data['day']}%\n"
                f"Weekly: {'📈' if data['week'] > 0 else '📉'} {data['week']}%\n\n"
                f"{t['menu']}"
            }

    # AI
    if st["step"] == "AI":
        if msg == "back":
            st["step"] = "MENU"
            return {"reply": t["menu"]}
        return {"reply": agri_llm(msg_raw, st["mandi"], st["lang"])}

    USER_STATE.pop(req.user_id, None)
    return {"reply": TEXT["en"]["lang"]}


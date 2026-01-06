import streamlit as st
import requests
import pandas as pd
from sklearn.linear_model import LinearRegression
import random
import numpy as np
import sqlite3
import json
from datetime import datetime
import datetime

# 🔐 Ключи
OPENWEATHER_API_KEY = "a388c380237889d35fdf0d11e274c901"
OPENAI_API_KEY = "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"


# 📦 Получение данных о погоде
def get_weather_data(city):
    url = f"http://api.openweathermap.org/data/2.5/forecast?q={city}&units=metric&appid={OPENWEATHER_API_KEY}"
    res = requests.get(url)
    return res.json()


# 🤖 Комментарий от AI

def get_ai_comment(city, description):
    prompt = f"Погода в городе {city}: {description}. Напиши короткий комментарий, как это может повлиять на людей."

    try:
        res = requests.post(
            "https://api.openai.com/v1/completions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            json={
                "model": "gpt-3.5-turbo",
                "prompt": prompt,
                "max_tokens": 50
            },
            timeout=10
        )
        res_json = res.json()
        if "choices" in res_json:
            return res_json["choices"][0]["text"].strip()
        else:
            return "❗️ Ошибка OpenAI: " + res_json.get("error", {}).get("message", "Неизвестная ошибка.")
    except Exception as e:
        return f"❗️ Ошибка при подключении к OpenAI: {str(e)}"


# 📊 ML-прогноз
def predict_weather(df):
    df['timestamp'] = pd.to_datetime(df['dt_txt'])
    df['temp_next'] = df['main.temp'].shift(-1)

    X = df[['main.temp', 'main.pressure', 'main.humidity']].dropna()
    y = df['temp_next'].dropna()

    if len(X) > 1:
        model = LinearRegression()
        model.fit(X[:len(y)], y)
        latest = X.iloc[-1].values.reshape(1, -1)
        prediction = model.predict(latest)[0]
        return prediction
    else:
        return None


# 🌤 Интерфейс
st.set_page_config(page_title="Прогноз", layout="wide")

# ======= ЛОГО И ИНФО В САЙДБАРЕ =======
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/869/869869.png", width=80)  # логотип
    st.markdown("<h2 style='color:white;'>AliWeather</h2>", unsafe_allow_html=True)

    menu = st.radio(
        "Навигация",
        ("🌦 Прогноз", "🤖 Ассистент", "⚔️ Weather Fight", "☁️ Факты дня", "🔔 Напоминания")
    )

    theme = st.selectbox("🎨 Тема оформления", ["Тёмная", "Светлая"])

    st.markdown("<div class='credits' style='margin-top: 50px;'>Developed by: <b>Alibumba</b></div>",
                unsafe_allow_html=True)

# ======= ТЕМА (фон и цвет) =======
if theme == "Светлая":
    bg_color = "#f5f5f5"
    text_color = "#000000"
else:
    bg_color = "#1c1c1c"
    text_color = "#ffffff"

st.markdown(f"""
    <style>
    .block-container {{
        background-color: {bg_color};
        color: {text_color};
    }}
    </style>
""", unsafe_allow_html=True)

# ======= ОСНОВНАЯ ОБЛАСТЬ =======
if menu == "🌦 Прогноз":
    st.title("🌤 Прогноз погоды")
    st.write("Добро пожаловать на главную страницу!")

    city = st.text_input("Введите город", "Алматы")

    if city:
        data = get_weather_data(city)
        if data.get("cod") != "200":
            st.error("Город не найден. Проверьте название.")
        else:
            df = pd.json_normalize(data['list'])

            # ⏱️ Текущая погода
            current = df.iloc[0]
            temp_now = current['main.temp']
            description = current['weather'][0]['description']
            icon = current['weather'][0]['icon']

            st.subheader(f"Сейчас в {city}")
            col1, col2 = st.columns([2, 1])
            col1.metric("Температура", f"{temp_now:.1f} °C")
            col2.image(f"http://openweathermap.org/img/wn/{icon}@2x.png", width=80)
            st.write(f"Состояние: {description.capitalize()}")

            # 🧠 AI-комментарий
            ai_comment = get_ai_comment(city, description)
            st.info(f"🤖 AI-комментарий: {ai_comment}")
            # 🔮 ML-прогноз
            ml_prediction = predict_weather(df)
            if ml_prediction:
                st.subheader("📊 Прогноз на основе машинного обучения")
                st.write(f"🔮 Прогноз модели: {ml_prediction:.1f}°C")

                # Комментарий по разнице
                temp_diff = ml_prediction - temp_now
                if temp_diff > 0:
                    st.write(f"📈 Температура увеличится на {temp_diff:.1f}°C. Будьте готовы к потеплению.")
                elif temp_diff < 0:
                    st.write(f"📉 Температура снизится на {abs(temp_diff):.1f}°C. Ожидайте похолодание.")
                else:
                    st.write(f"📊 Прогноз совпадает с текущими показателями.")

                st.info(
                    "Этот прогноз основан на машинном обучении и показывает вероятные изменения температуры на основе исторических данных.")
            else:
                st.warning("Недостаточно данных для ML-прогноза.")

            # 📅 5-дневный прогноз (первые 5 дней по 1 записи)
            st.subheader("🗓 5-дневный прогноз")
            cols = st.columns(5)
            weather_translations = {
                "clear sky": "Ясно",
                "few clouds": "Малооблачно",
                "scattered clouds": "Рассеянные облака",
                "broken clouds": "Облачно с прояснениями",
                "shower rain": "Ливень",
                "rain": "Дождь",
                "light rain": "Небольшой дождь",
                "moderate rain": "Умеренный дождь",
                "thunderstorm": "Гроза",
                "snow": "Снег",
                "mist": "Туман"
            }
            for i in range(5):
                point = df.iloc[i * 8]  # каждые 8 записей ~ сутки
                day = point['dt_txt'][:10]
                temp = point['main.temp']
                icon = point['weather'][0]['icon']
                desc_en = point['weather'][0]['description']
                description = weather_translations.get(desc_en.lower(), desc_en.capitalize())

                with cols[i]:
                    st.markdown(
                        f"""
                                    <div style="background: linear-gradient(#A9CCE3, #2E86C1); padding:10px; border-radius:10px; text-align:center; box-shadow: 0 4px 8px rgba(0,0,0,0.2)">
                                        <b>{pd.to_datetime(day).strftime('%d %B')}</b><br>
                                        <span style='font-size:20px'>{temp:.1f}°C</span><br>
                                        <img src='http://openweathermap.org/img/wn/{icon}.png' width='50'><br>
                                        <span style='font-size:12px; color:{text_color}'>{description}</span>

                                    </div>
                                    """, unsafe_allow_html=True)

            # 📎 Ссылка на ассистента
            st.markdown("---")
            st.markdown(
                "<p style='font-size:14px; text-align:center'>Хочешь подробнее узнать о погоде или получить советы? Перейди во вкладку 🤖 <b>Ассистент</b>.</p>",
                unsafe_allow_html=True)

elif menu == "🤖 Ассистент":
    st.title("🤖 ИИ-ассистент")
    st.write("Взаимодействие с ИИ.")

        # Ввод города
    city = st.text_input("Введите город", "Алматы")

    if city:
        # Получаем данные о погоде
        data = get_weather_data(city)
        if data.get("cod") != "200":
            st.error("Город не найден. Проверьте название.")
        else:
            df = pd.json_normalize(data['list'])

            # ⏱️ Текущая погода
            current = df.iloc[0]
            temp_now = current['main.temp']
            description = current['weather'][0]['description']

            # 🧠 AI-комментарий
            ai_comment = get_ai_comment(city, description)
            st.info(f"🤖 AI-комментарий: {ai_comment}")
            # Предоставляем советы на основе погоды
            if "rain" in description.lower():
                st.write("🌧 Совет: Не забудьте взять зонт!")
            elif "clear" in description.lower():
                st.write("☀️ Совет: Отличный день для прогулки на свежем воздухе!")
            elif "snow" in description.lower():
                st.write("❄️ Совет: Одевайтесь теплее, возможно, снегопад.")
            else:
                st.write("🌤 Совет: Подготовьтесь к непредсказуемой погоде.")

                # Общие советы
            st.subheader("🤖 Общие советы:")
            st.write("1. Для активных людей: лучше избегать длительных прогулок в сильный дождь или снег.")
            st.write("2. В жаркие дни важно следить за уровнем гидратации.")
            st.write("3. В случае грозы лучше оставаться в помещении.")

                # Дополнительные вопросы от пользователя
            user_question = st.text_input("Задайте вопрос ИИ-ассистенту")

            if user_question:
                ai_answer = get_ai_comment(city, user_question)
                st.info(f"Ответ от ИИ: {ai_answer}")

# Инициализация базы данных
def init_db():
    conn = sqlite3.connect('game_data.db')
    c = conn.cursor()
    c.execute('''
    CREATE TABLE IF NOT EXISTS users (
        username TEXT PRIMARY KEY,
        password TEXT,
        coins INTEGER,
        inventory TEXT,
        last_update TEXT,
        player_level INTEGER,
        player_exp INTEGER
    )
    ''')
    conn.commit()
    conn.close()

#init_db()
# Инициализация базы данных пользователей
if 'users' not in st.session_state:
    st.session_state.users = {}


# Функция для регистрации
def register_user():
    username = st.text_input("Введите логин")
    password = st.text_input("Введите пароль", type='password')

    if st.button("Зарегистрироваться"):
        if username in st.session_state.users:
            st.error("Пользователь с таким логином уже существует!")
        else:
            # Сохраняем данные как в базе данных, так и в сессии
            st.session_state.users[username] = {'password': password, 'level': 1, 'exp': 0}

            # Сохраняем в базу данных
            conn = sqlite3.connect("game_data.db")
            c = conn.cursor()
            c.execute('''
                INSERT INTO users (username, password, coins, inventory, player_level, player_exp, last_update)
                VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
            ''', (username, password, 0, json.dumps([]), 1, 0))
            conn.commit()
            conn.close()

            st.success("Регистрация успешна!")


# Функция для логина
def login_user():
    username = st.text_input("Введите логин")
    password = st.text_input("Введите пароль", type='password')

    if st.button("Войти"):
        # Подключаемся к базе и ищем пользователя
        conn = sqlite3.connect("game_data.db")
        c = conn.cursor()
        c.execute("SELECT password, coins, inventory, player_level, player_exp FROM users WHERE username=?", (username,))
        result = c.fetchone()
        conn.close()

        if result is None:
            st.error("Пользователь не найден!")
        elif result[0] != password:
            st.error("Неверный пароль!")
        else:
            st.success("Вход успешен!")
            st.session_state.current_user = username
            st.session_state.coins = result[1]
            st.session_state.inventory = json.loads(result[2]) if result[2] else []
            st.session_state.player_level = result[3]
            st.session_state.player_exp = result[4]


def save_user_data():
    if "current_user" not in st.session_state:
        return  # Нет активного пользователя — нечего сохранять

    username = st.session_state.current_user
    password = st.session_state.users[username]["password"]
    coins = st.session_state.coins
    inventory_json = json.dumps(st.session_state.inventory)
    level = st.session_state.player_level
    exp = st.session_state.player_exp

    conn = sqlite3.connect("game_data.db")
    c = conn.cursor()
    c.execute('''
        INSERT INTO users (username, password, coins, inventory, player_level, player_exp, last_update)
        VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
        ON CONFLICT(username) DO UPDATE SET
            password=excluded.password,
            coins=excluded.coins,
            inventory=excluded.inventory,
            player_level=excluded.player_level,
            player_exp=excluded.player_exp,
            last_update=datetime('now')
    ''', (username, password, coins, inventory_json, level, exp))

    conn.commit()
    conn.close()






# ============================= ДАННЫЕ И ИГРОВЫЕ ФУНКЦИИ =============================
THREATS = [
    {"name": "Ливень", "level": 1},
    {"name": "Снегопад", "level": 1},
    {"name": "Град", "level": 2},
    {"name": "Жара", "level": 2},
    {"name": "Ураган", "level": 3},
    {"name": "Метель", "level": 3},
]

# Примеры карт
ALL_CARDS = [
    {"name": "Зонт", "level": 1, "effective_against": ["Ливень"]},
    {"name": "Шапка", "level": 1, "effective_against": ["Снегопад"]},
    {"name": "Куртка", "level": 2, "effective_against": ["Град", "Жара"]},
    {"name": "Камуфляж", "level": 3, "effective_against": ["Ураган", "Метель"]},
    {"name": "Защитный купол", "level": 3, "effective_against": ["Ливень", "Снегопад", "Град", "Жара", "Ураган", "Метель"]},
]


# Начальные данные для игрока
def init_player():
    st.session_state.coins = 50
    st.session_state.inventory = random.sample(ALL_CARDS, 10)  # 10 случайных карт
    st.session_state.username = ""
    st.session_state.password = ""
    st.session_state.player_level = 1
    st.session_state.player_exp = 0

# Пополнение инвентаря
def replenish_inventory():
    st.session_state.inventory.extend(random.sample(ALL_CARDS, 10))  # Добавляем 10 карт случайным образом
    st.session_state.coins += 50  # Дополнительно даём бонус за пополнение


if "coins" not in st.session_state:
    st.session_state.coins = 50
if "inventory" not in st.session_state:
    st.session_state.inventory = []

# Инициализация значений в session_state, если они еще не установлены
if 'player_level' not in st.session_state:
    st.session_state.player_level = 1  # Начальный уровень

if 'player_exp' not in st.session_state:
    st.session_state.player_exp = 0  # Начальный опыт


# ============================= ФУНКЦИИ =============================

# Функция покупки карты
def buy_card():
    if st.session_state.coins < 20:
        st.warning("Недостаточно монет!")
        return
    card = random.choice(ALL_CARDS)
    st.session_state.inventory.append(card)
    st.session_state.coins -= 20
    st.success(f"Вы получили карту: {card['name']}")

# Функция сражения
def fight():
    if 'current_threat' not in st.session_state:
        st.session_state.current_threat = random.choice(THREATS)

    threat = st.session_state.current_threat
    st.write(f"Угроза: **{threat['name']}** (уровень {threat['level']})")


    usable_cards = [card for card in st.session_state.inventory]
    selected_card_name = st.selectbox("Выберите карту для защиты:", [card['name'] for card in usable_cards])


    if st.button("Атаковать"):
        selected_card = next(card for card in usable_cards if card['name'] == selected_card_name)

        if threat['name'] in selected_card['effective_against']:
            st.success("🎉 Победа над угрозой!")
            st.session_state.coins += 10
            st.session_state.player_exp += 250
            check_level_up()
        else:
            st.warning("⚠️ Карта не сработала.")

        # Завершаем бой, удаляем угрозу
        del st.session_state.current_threat
        # Сохранение данных игрока
        save_user_data()  # Сохраняем данные после боя


        # Шанс сохранения карты
        if random.random() < 0.1:
            st.info("Карта сохранена!")
        else:
            st.session_state.inventory.remove(selected_card)
            st.info("Карта сгорела.")

            # Сохраняем данные после удаления карты
            save_user_data()  # Сохраняем изменения после удаления карты

# Проверка уровня персонажа
def check_level_up():
    # Прокачка уровня
    exp_threshold = st.session_state.player_level * 1000  # Порог для повышения уровня
    if st.session_state.player_exp >= exp_threshold:
        st.session_state.player_exp -= exp_threshold
        st.session_state.player_level += 1
        st.success(f"🎉 Поздравляем! Ваш уровень увеличен до {st.session_state.player_level}!")

# Экстра кнопка для поплачивания
def cry_for_coins():
    st.session_state.coins += 100
    st.success("Вы поплакали и получили 100 монет!")


if menu == "⚔️ Weather Fight":
    # Если выбрана вкладка "Weather Fight", показываем формы для регистрации и входа
    choice = st.radio("Выберите действие", ["Регистрация", "Вход"])

    if choice == "Регистрация":
        register_user()
    elif choice == "Вход":
        login_user()

    sub_menu = st.radio("Выберите раздел:", ["🎮 Играть", "📜 Правила", "🃏 Карты", "🛒 Магазин", "🎒 Инвентарь", "🧑‍💼 Уровень персонажа"])

    if sub_menu == "🎮 Играть":
        st.subheader("🎮 Бой с погодной угрозой")
        if not st.session_state.inventory:
            st.warning("У вас нет карт. Купите их в магазине.")
        else:
            fight()

    elif sub_menu == "📜 Правила":
        st.markdown("""
        **Weather Fight — правила:**
        - Вам даются погодные угрозы разного уровня (1-3).
        - Используйте карты для защиты.
        - Победа даёт **+10 монет**.
        - Карта **может сгореть** (90% шанс) после использования.
        - Любую карту можно использовать, но если она неэффективна — она просто сгорает.
        """)

    elif sub_menu == "🃏 Карты":
        st.subheader("🃏 Все карты")
        for card in ALL_CARDS:
            st.markdown(f"**{card['name']}** — уровень {card['level']} | Эффективна против: {', '.join(card['effective_against'])}")

    elif sub_menu == "🛒 Магазин":
        st.subheader("🛒 Магазин")
        st.write(f"У вас: **{st.session_state.coins}** монет")
        if st.button("Купить случайную карту (20 монет)"):
            buy_card()
        if st.button("Поплакать и выпросить 100 монет"):
            cry_for_coins()

    elif sub_menu == "🎒 Инвентарь":
        st.subheader("🎒 Ваш инвентарь")
        if st.session_state.inventory:
            for card in st.session_state.inventory:
                st.markdown(f"- **{card['name']}** (уровень {card['level']})")
        else:
            st.info("Инвентарь пуст.")

    elif sub_menu == "🧑‍💼 Уровень персонажа":
        st.subheader(f"💎 Уровень: {st.session_state.player_level}")
        st.write(f"Опыт: {st.session_state.player_exp} / {st.session_state.player_level * 1000} для следующего уровня")
        st.write("Продолжайте играть, чтобы набирать опыт и повышать уровень!")


def get_random_wikipedia_facts(count=5):
    url = "https://ru.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "generator": "random",
        "grnnamespace": 0,
        "prop": "extracts",
        "exintro": True,
        "explaintext": True,
        "grnlimit": count
    }

    response = requests.get(url, params=params)
    facts = []

    if response.status_code == 200:
        pages = response.json().get("query", {}).get("pages", {})
        for page in pages.values():
            title = page.get("title", "Без названия")
            extract = page.get("extract", "Нет описания.")
            facts.append((title, extract))
    else:
        facts.append(("Ошибка", "Не удалось получить данные с Wikipedia."))

    return facts

# Функция для отображения фактов
def show_facts():
    if "facts" not in st.session_state:
        st.session_state.facts = get_random_wikipedia_facts()

    for i, (title, extract) in enumerate(st.session_state.facts):
        st.subheader(f"{i+1}. {title}")
        st.write(extract)

# Функция для обновления фактов
def show_more_facts():
    st.session_state.facts = get_random_wikipedia_facts()


if menu == "☁️ Факты дня":
    st.title("☁️ Факты дня с Википедии")

    # Инициализируем флаг для отображения фактов
    if "show_facts" not in st.session_state:
        st.session_state.show_facts = False

    if st.button("Показать ещё факты"):
        st.session_state.facts = get_random_wikipedia_facts()
        st.session_state.show_new_facts = True

    if st.session_state.get("facts"):
        show_facts()
        st.session_state.show_new_facts = False



def get_weather_forecast(city):
    api_key = "a388c380237889d35fdf0d11e274c901"  # вставь API-ключ
    url = f"https://api.openweathermap.org/data/2.5/forecast?q={city}&appid={api_key}&lang=ru&units=metric"
    response = requests.get(url)
    return response.json() if response.status_code == 200 else None

def generate_weather_reminder(forecast_data):
    tomorrow = (datetime.datetime.now() + datetime.timedelta(days=1)).date()

    messages = []

    for entry in forecast_data["list"]:
        dt = datetime.datetime.fromtimestamp(entry["dt"]).date()
        if dt != tomorrow:
            continue

        temp = entry["main"]["temp"]
        weather = entry["weather"][0]["main"].lower()
        wind = entry["wind"]["speed"]

        if "дожд" in weather:
            messages.append(random.choice([
                "Завтра будет дождь — захвати зонт ☔",
                "Похоже, завтра мокро. Береги обувь!",
                "Дождь на завтра. Лучше оденься посуше."
            ]))

        if temp <= 5:
            messages.append(random.choice([
                "Будет холодно, оденься потеплее ❄️",
                "На завтра обещают прохладу. Шапку не забудь!",
                "Холодно будет. Лучше взять перчатки."
            ]))

        if temp >= 30:
            messages.append(random.choice([
                "Завтра очень жарко — не забудь воду и кепку! ☀️",
                "Будет пекло. Найди тенёк!",
                "Ожидается жара. Помни про солнцезащитный крем!"
            ]))

        if wind >= 10:
            messages.append(random.choice([
                "Сильный ветер завтра — куртку не забудь 🌬️",
                "Будет ветрено. Лучше надень что-то с капюшоном.",
                "Ожидается порывистый ветер. Береги шапку!"
            ]))

    return messages if messages else ["Завтра обычная погода, но всё равно будь осторожен!"]
if menu == "🔔 Напоминания":
    st.title("🔔 Напоминания")
    city = st.text_input("Введите город", "Алматы")

    if st.button("Проверить напоминания на завтра"):
        forecast = get_weather_forecast(city)
        if forecast:
            reminders = generate_weather_reminder(forecast)
            for r in reminders:
                st.info(r)
        else:
            st.error("Не удалось получить прогноз погоды.")
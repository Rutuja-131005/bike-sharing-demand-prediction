"""Render a crisp dark-theme IDE screenshot of train_model.py + observed output."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


OUT_PATH = Path(__file__).parent / "outputs" / "code_screenshot.png"


def load_mono(size: int) -> ImageFont.FreeTypeFont:
    for candidate in [
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\cour.ttf",
        r"C:\Windows\Fonts\lucon.ttf",
    ]:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def main() -> None:
    width, height = 1180, 740
    img = Image.new("RGB", (width, height), "#1E1E2E")
    draw = ImageDraw.Draw(img)

    # Window header bar
    draw.rectangle([0, 0, width, 44], fill="#181825")
    for idx, color in enumerate(["#F38BA8", "#F9E2AF", "#A6E3A1"]):
        cx = 24 + idx * 24
        draw.ellipse([cx - 7, 15, cx + 7, 29], fill=color)

    title_font = load_mono(17)
    code_font = load_mono(16)
    term_font = load_mono(15)

    draw.text((110, 13), "train_model.py — Bike Sharing Demand Prediction", fill="#CDD6F4", font=title_font)

    code_lines = [
        ("# Feature engineering & preprocessing pipeline", "#6C7086"),
        ("df['Month'] = parsed_date.dt.month", "#CDD6F4"),
        ("df['DayOfWeek'] = parsed_date.dt.dayofweek", "#CDD6F4"),
        ("df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)", "#CDD6F4"),
        ("df['HourSin'] = np.sin(2 * np.pi * df['Hour'] / 24.0)", "#CDD6F4"),
        ("df['HourCos'] = np.cos(2 * np.pi * df['Hour'] / 24.0)", "#CDD6F4"),
        ("", "#CDD6F4"),
        ("preprocessor = ColumnTransformer([", "#89B4FA"),
        ("    ('num', StandardScaler(), num_cols),", "#A6E3A1"),
        ("    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),", "#A6E3A1"),
        ("])", "#89B4FA"),
        ("", "#CDD6F4"),
        ("model = HistGradientBoostingRegressor(", "#F9E2AF"),
        ("    max_iter=300, learning_rate=0.06, max_leaf_nodes=45, random_state=42", "#FAB387"),
        (")", "#F9E2AF"),
        ("pipe = Pipeline([('prep', preprocessor), ('model', model)])", "#CDD6F4"),
        ("pipe.fit(X_train, y_train)  # 7,008 train / 1,752 test rows", "#89DCEB"),
        ("preds = np.clip(pipe.predict(X_test), 0, None)", "#CDD6F4"),
        ("r2 = r2_score(y_test, preds)", "#CDD6F4"),
        ("rmse = root_mean_squared_error(y_test, preds)", "#CDD6F4"),
        ("mae = mean_absolute_error(y_test, preds)", "#CDD6F4"),
    ]

    y = 60
    for i, (line, color) in enumerate(code_lines, 1):
        draw.text((22, y), f"{i:2d}", fill="#585B70", font=code_font)
        draw.text((62, y), line, fill=color, font=code_font)
        y += 22

    # Terminal pane at bottom
    term_top = 515
    draw.rectangle([0, term_top, width, height], fill="#11111B")
    draw.line([0, term_top, width, term_top], fill="#313244", width=2)
    draw.text((24, term_top + 10), "TERMINAL  |  python train_model.py", fill="#89B4FA", font=term_font)

    term_lines = [
        ("Dataset: 8,760 rows x 14 cols (2017-12-01 to 2018-11-30) | Nulls: 0", "#CDD6F4"),
        ("Model                 R2       RMSE      MAE", "#94E2D5"),
        ("HistGradientBoosting  0.9484   146.60    81.23   [BEST]", "#A6E3A1"),
        ("Extra Trees           0.9384   160.25    86.58", "#CDD6F4"),
        ("Random Forest         0.9278   173.41    98.18", "#CDD6F4"),
        ("Decision Tree         0.8525   247.87   137.48", "#CDD6F4"),
        ("Ridge Regression      0.5634   426.52   309.46", "#CDD6F4"),
    ]
    ty = term_top + 38
    for line, color in term_lines:
        draw.text((24, ty), line, fill=color, font=term_font)
        ty += 25

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT_PATH)
    print("Saved:", OUT_PATH)


if __name__ == "__main__":
    main()

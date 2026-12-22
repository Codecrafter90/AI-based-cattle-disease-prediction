"""CattleCare AI: local cattle image screening dashboard."""

import html
import hashlib
import json
from datetime import date
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from src.analytics import load_evaluation_metrics, summarize_predictions
from src.database import (
    add_prediction,
    clear_predictions,
    delete_prediction,
    get_predictions,
    initialize_database,
)
from src.predict import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH, load_model_bundle, predict_image
from src.translations import TRANSLATIONS, translate
from src.tabular_prediction import (
    DEFAULT_TABULAR_METADATA_PATH,
    DEFAULT_TABULAR_MODEL_PATH,
    load_tabular_model_bundle,
    score_tabular_frame,
)
from src.veterinary import (
    LocationNotFoundError,
    VeterinaryDirectoryError,
    find_veterinary_offices,
)

ROOT = Path(__file__).resolve().parent
CSS_PATH = ROOT / "styles" / "custom.css"
NAVIGATION = (
    "Dashboard", "Disease Prediction", "CSV Risk Prediction", "Prediction History",
    "Disease Information", "Analytics", "About Project", "Settings",
)
CLASS_LABELS = {"Healthy": "Healthy", "Lumpy_Skin_Disease": "Lumpy Skin Disease"}
LANGUAGE_CODES = {"English": "en-US", "ಕನ್ನಡ": "kn-IN", "हिन्दी": "hi-IN"}

st.set_page_config(
    page_title="CattleCare AI | Cattle Health",
    page_icon="🐄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def t(key):
    return translate(st.session_state.get("language", "English"), key)


def install_styles():
    if CSS_PATH.is_file():
        st.markdown(CSS_PATH.read_text(encoding="utf-8"), unsafe_allow_html=True)


def metric_card(icon, label, value, caption=""):
    st.markdown(
        f"""<div class="metric-card"><span class="metric-icon">{icon}</span>
        <div class="metric-label">{html.escape(str(label))}</div>
        <div class="metric-value">{html.escape(str(value))}</div>
        <div class="metric-label">{html.escape(str(caption))}</div></div>""",
        unsafe_allow_html=True,
    )


def class_label(label):
    return CLASS_LABELS.get(label, label.replace("_", " "))


def model_details():
    if not DEFAULT_MODEL_PATH.is_file() or not DEFAULT_METADATA_PATH.is_file():
        return None, None
    with DEFAULT_METADATA_PATH.open(encoding="utf-8") as file:
        metadata = json.load(file)
    return metadata, load_evaluation_metrics()


@st.cache_resource(show_spinner=False)
def cached_model(model_path, model_modified):
    del model_modified
    return load_model_bundle(model_path)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_veterinary_offices(location):
    return find_veterinary_offices(location)


@st.cache_resource(show_spinner=False)
def cached_tabular_model(model_path, model_modified, metadata_path, metadata_modified):
    del model_modified, metadata_modified
    return load_tabular_model_bundle(model_path, metadata_path)


def voice_button(message, language, key):
    escaped_message = json.dumps(message, ensure_ascii=True)
    locale = LANGUAGE_CODES.get(language, "en-US")
    if st.button(f"🔊 {t('voice')}", key=key):
        components.html(
            f"""<script>
            const utterance = new SpeechSynthesisUtterance({escaped_message});
            utterance.lang = {json.dumps(locale)};
            window.speechSynthesis.cancel();
            window.speechSynthesis.speak(utterance);
            </script>""",
            height=0,
        )


def result_message(label, language):
    return translate(language, "healthy_guidance" if label == "Healthy" else "disease_guidance")


def navigate_to_prediction():
    st.session_state["navigation"] = "Disease Prediction"


def dashboard(language):
    records = get_predictions()
    totals = summarize_predictions(records)
    _, metrics = model_details()
    accuracy = f"{metrics['accuracy']:.1%}" if metrics else t("not_trained")

    st.markdown(
        f"""<section class="hero"><span class="eyebrow">CATTLECARE AI&nbsp; · &nbsp;SMART FARMING</span>
        <h1>{html.escape(t("welcome"))}</h1>
        <p>{html.escape(t("tagline"))}</p>
        <p style="font-size:.86rem;opacity:.76">🗓️ {date.today().strftime("%A, %d %B %Y")}</p></section>""",
        unsafe_allow_html=True,
    )
    columns = st.columns(4)
    cards = [
        ("📊", t("total_predictions"), totals["total"], "Saved on this device"),
        ("🌿", t("healthy"), totals["healthy"], "Model result"),
        ("🩺", t("suspected"), totals["suspected"], "Veterinary review advised"),
        ("🎯", t("model_accuracy"), accuracy, "Held-out test set" if metrics else "Train to see real results"),
    ]
    for column, (icon, label, value, caption) in zip(columns, cards):
        with column:
            metric_card(icon, label, value, caption)

    st.write("")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown(f"### {t('quick_prediction')}")
        st.markdown(
            f"""<div class="content-card"><div style="font-size:2rem">🐄</div>
            <h3>{html.escape(t("upload_title"))}</h3>
            <p>{html.escape(t("upload_hint"))}</p></div>""",
            unsafe_allow_html=True,
        )
        st.button(
            t("analyze"), type="primary", key="dashboard_predict",
            on_click=navigate_to_prediction,
        )
    with right:
        st.markdown(f"### {t('recent')}")
        if not records:
            st.info(t("no_history"))
        for record in records[:3]:
            label = class_label(record["predicted_label"])
            preview_col, prediction_col = st.columns([1, 3])
            with preview_col:
                if record.get("image"):
                    st.image(BytesIO(record["image"]), width=76)
                else:
                    st.markdown("🐄")
            with prediction_col:
                st.markdown(
                    f"""<div class="content-card" style="margin-bottom:.65rem;padding:.9rem 1rem">
                    <b>{'🌿' if record['predicted_label']=='Healthy' else '🟠'} {html.escape(label)}</b>
                    <span style="float:right;color:#64748b">{record['confidence']:.0%}</span><br>
                    <span style="color:#64748b;font-size:.84rem">{html.escape(record['image_name'])}</span></div>""",
                    unsafe_allow_html=True,
                )
    st.markdown(f"### {t('disease_overview')}")
    healthy, disease = st.columns(2)
    with healthy:
        st.markdown(
            '<div class="content-card"><h3>🌿 Healthy Cattle</h3><p>Observe appetite, activity, skin and coat condition. Maintain clean water, balanced feed, good hygiene and preventive veterinary checkups.</p></div>',
            unsafe_allow_html=True,
        )
    with disease:
        st.markdown(
            '<div class="content-card"><h3>🟠 Lumpy Skin Disease</h3><p>Skin nodules, fever and swelling can have several causes. Contact a veterinarian for examination and follow local disease-control guidance.</p></div>',
            unsafe_allow_html=True,
        )


def prediction_page(language):
    st.title(f"🔬 {t('Disease Prediction')}")
    st.write("Upload a clear cattle image. The model result is an initial screening aid only.")
    upload_key = f"prediction_upload_{st.session_state.get('upload_epoch', 0)}"
    uploaded = st.file_uploader(
        t("upload_title"), type=["jpg", "jpeg", "png"], key=upload_key,
        help="JPG, JPEG, or PNG images are supported.",
    )
    if uploaded is None:
        st.markdown(
            f"""<div class="content-card" style="text-align:center;padding:2rem">
            <div style="font-size:2.5rem">📷</div><h3>{html.escape(t("upload_subtitle"))}</h3>
            <p>JPG · JPEG · PNG</p></div>""",
            unsafe_allow_html=True,
        )
        return
    raw_image = uploaded.getvalue()
    image_digest = hashlib.sha256(raw_image).hexdigest()
    try:
        from PIL import Image
        image = Image.open(BytesIO(raw_image))
        image.verify()
        image = Image.open(BytesIO(raw_image)).convert("RGB")
    except (OSError, ValueError) as exc:
        st.error(f"Could not open this image. Please choose a valid JPG, JPEG, or PNG file. Details: {exc}")
        return
    left, right = st.columns([1, 1.15])
    with left:
        st.image(image, caption=uploaded.name, use_container_width=True)
        if st.button(f"✕ {t('remove_image')}", key="remove_uploaded_image"):
            st.session_state["upload_epoch"] = st.session_state.get("upload_epoch", 0) + 1
            st.session_state.pop("last_prediction", None)
            st.rerun()
    with right:
        st.markdown(
            f"""<div class="content-card"><div class="section-label">CATTLE IMAGE SCREENING</div>
            <h3>{html.escape(uploaded.name)}</h3><p>{image.width} × {image.height} px</p>
            <p>{html.escape(t("preliminary"))}</p></div>""",
            unsafe_allow_html=True,
        )
        if st.button(t("analyze"), type="primary", key="analyze_image", use_container_width=True):
            try:
                with st.spinner("AI is analyzing the cattle image..."):
                    modified = DEFAULT_MODEL_PATH.stat().st_mtime_ns
                    model, metadata = cached_model(str(DEFAULT_MODEL_PATH), modified)
                    result = predict_image(BytesIO(raw_image), model, metadata)
                    record_id = add_prediction(
                        uploaded.name, result["label"], result["confidence"], raw_image
                    )
                st.session_state["last_prediction"] = {
                    **result, "image_name": uploaded.name, "image": raw_image, "record_id": record_id,
                    "image_digest": image_digest,
                }
                st.success("Analysis complete. Please review the guidance below.")
            except FileNotFoundError:
                st.error(t("no_model"))
                st.info(t("csv_model_separate_notice"))
            except (ValueError, OSError) as exc:
                st.error(f"Prediction could not be completed. {exc}")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
    result = st.session_state.get("last_prediction")
    if result and result["image_digest"] == image_digest:
        label = class_label(result["label"])
        is_healthy = result["label"] == "Healthy"
        st.write("")
        st.markdown(
            f"""<div class="result-card {' ' if is_healthy else 'result-warning'}">
            <div class="section-label">{html.escape(t("prediction_result"))}</div>
            <h2>{'🌿' if is_healthy else '🟠'} {html.escape(label)}</h2>
            <p>{html.escape(result_message(result['label'], language))}</p>
            <b>{html.escape(t("confidence"))}: {result['confidence']:.1%}</b></div>""",
            unsafe_allow_html=True,
        )
        st.progress(result["confidence"])
        st.caption(t("preliminary"))
        speak_text = f"{label}. {result_message(result['label'], language)}"
        voice_button(speak_text, language, f"voice_{result['record_id']}")
        if result["label"] == "Lumpy_Skin_Disease":
            st.markdown(f"### {t('lsd_action_heading')}")
            st.warning(t("lsd_action_guidance"))
            st.info(t("lsd_care_guidance"))
            st.markdown(f"### {t('nearby_vets')}")
            location = st.text_input(
                t("location_hint"),
                key=f"vet_location_{result['record_id']}",
                help=t("vet_lookup_disclosure"),
            )
            st.caption(t("vet_lookup_disclosure"))
            if st.button(t("search_vets"), key=f"search_vets_{result['record_id']}"):
                try:
                    directory = cached_veterinary_offices(location)
                    st.session_state["nearby_vets"] = {
                        "location": location.strip(),
                        "area": directory["area"],
                        "offices": directory["offices"],
                    }
                except LocationNotFoundError:
                    st.session_state.pop("nearby_vets", None)
                    st.warning(t("location_not_found"))
                except ValueError as exc:
                    st.session_state.pop("nearby_vets", None)
                    st.warning(str(exc))
                except VeterinaryDirectoryError as exc:
                    st.session_state.pop("nearby_vets", None)
                    st.error(f"{t('vet_lookup_error')} {exc}")

            nearby_vets = st.session_state.get("nearby_vets")
            if nearby_vets and nearby_vets["location"] == location.strip():
                st.caption(f"{t('search_centered_on')}: {html.escape(nearby_vets['area'])}")
                if not nearby_vets["offices"]:
                    st.info(t("no_vets_found"))
                for office in nearby_vets["offices"]:
                    with st.container(border=True):
                        st.markdown(f"**{html.escape(office['name'])}**")
                        st.write(office["address"])
                        st.caption(f"{office['distance_km']:.1f} km")
                        if office["phone"]:
                            phone = str(office["phone"])
                            st.write(f"{t('vet_phone')}: {phone}")
                            st.link_button(
                                t("call_vet"), f"tel:{quote(phone, safe='+')}"
                            )
                        else:
                            st.caption(t("vet_phone_not_listed"))
                        st.link_button(t("view_map"), office["map_url"])


def csv_risk_prediction_page():
    st.title(f"📄 {t('CSV Risk Prediction')}")
    st.write(t("csv_risk_intro"))
    st.warning(t("csv_risk_disclaimer"))

    if not DEFAULT_TABULAR_MODEL_PATH.is_file() or not DEFAULT_TABULAR_METADATA_PATH.is_file():
        st.error(t("csv_risk_model_missing"))
        st.code(
            "python -m src.train_tabular_model --csv "
            '"C:\\Users\\mpbip\\Downloads\\7pyhbzb2n9-1\\Lumpy skin disease data.csv"',
            language="powershell",
        )
        return

    try:
        model, metadata = cached_tabular_model(
            str(DEFAULT_TABULAR_MODEL_PATH),
            DEFAULT_TABULAR_MODEL_PATH.stat().st_mtime_ns,
            str(DEFAULT_TABULAR_METADATA_PATH),
            DEFAULT_TABULAR_METADATA_PATH.stat().st_mtime_ns,
        )
    except (OSError, ValueError, TypeError) as exc:
        st.error(f"{t('csv_risk_model_error')} {exc}")
        return

    st.caption(t("csv_risk_required"))
    st.code(", ".join(metadata["feature_columns"]))
    st.caption(f"{t('csv_risk_ignored')}: {', '.join(metadata['excluded_columns'])}")
    uploaded = st.file_uploader(
        t("csv_risk_upload"), type=["csv"], key="csv_risk_upload"
    )
    if uploaded is None:
        return

    raw_csv = uploaded.getvalue()
    upload_digest = hashlib.sha256(raw_csv).hexdigest()
    if st.button(t("csv_risk_score"), type="primary", key="score_risk_csv"):
        try:
            input_frame = pd.read_csv(BytesIO(raw_csv), low_memory=False)
            scored_frame = score_tabular_frame(input_frame, model, metadata)
            st.session_state["last_tabular_prediction"] = {
                "digest": upload_digest,
                "frame": scored_frame,
            }
        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            ValueError,
        ) as exc:
            st.session_state.pop("last_tabular_prediction", None)
            st.error(f"{t('csv_risk_input_error')} {exc}")

    prediction = st.session_state.get("last_tabular_prediction")
    if prediction and prediction["digest"] == upload_digest:
        scored_frame = prediction["frame"]
        lumpy_count = int(
            scored_frame["model_predicted_lumpy_label"].eq("Lumpy label").sum()
        )
        total_rows = len(scored_frame)
        metric_columns = st.columns(2)
        with metric_columns[0]:
            metric_card("📄", t("csv_rows_scored"), total_rows)
        with metric_columns[1]:
            metric_card("🟠", t("csv_lumpy_label_count"), lumpy_count)
        st.caption(t("csv_risk_score_note"))
        st.dataframe(scored_frame, use_container_width=True, height=440)
        st.download_button(
            t("csv_risk_download"),
            data=scored_frame.to_csv(index=False).encode("utf-8-sig"),
            file_name="lumpy-risk-scored.csv",
            mime="text/csv",
        )


def history_page(language):
    st.title(f"🗂️ {t('Prediction History')}")
    records = get_predictions()
    if not records:
        st.info(t("no_history"))
        return
    search_col, category_col, sort_col = st.columns([2, 1.1, 1])
    with search_col:
        query = st.text_input(t("search"))
    with category_col:
        category = st.selectbox(t("filter_category"), ["All", "Healthy", "Lumpy Skin Disease"])
    with sort_col:
        order = st.selectbox(t("sort"), [t("latest"), t("oldest")])
    start_date, end_date = st.columns(2)
    with start_date:
        date_from = st.date_input("From date", value=None)
    with end_date:
        date_to = st.date_input("To date", value=None)
    frame = pd.DataFrame(records)
    frame["parsed_date"] = pd.to_datetime(frame["created_at"], utc=True, errors="coerce")
    if query:
        frame = frame[frame["image_name"].str.contains(query, case=False, na=False)]
    if category != "All":
        wanted = "Healthy" if category == "Healthy" else "Lumpy_Skin_Disease"
        frame = frame[frame["predicted_label"] == wanted]
    if date_from:
        frame = frame[frame["parsed_date"].dt.date >= date_from]
    if date_to:
        frame = frame[frame["parsed_date"].dt.date <= date_to]
    frame = frame.sort_values("parsed_date", ascending=(order == t("oldest")))
    st.caption(f"{len(frame)} matching record(s)")
    for row in frame.to_dict("records"):
        with st.container(border=True):
            image_col, details_col, action_col = st.columns([1, 3, 1])
            with image_col:
                if row.get("image"):
                    st.image(BytesIO(row["image"]), use_container_width=True)
                else:
                    st.markdown("🐄")
            with details_col:
                st.markdown(f"**{html.escape(class_label(row['predicted_label']))}**")
                st.write(f"{row['image_name']} · {row['confidence']:.1%}")
                st.caption(row["parsed_date"].strftime("%Y-%m-%d %H:%M UTC") if pd.notna(row["parsed_date"]) else row["created_at"])
                with st.expander("View details"):
                    st.write(f"Record ID: {row['id']}")
                    st.write(f"Predicted category: {class_label(row['predicted_label'])}")
                    st.write(f"Model confidence: {row['confidence']:.1%}")
                    if row.get("image"):
                        st.image(BytesIO(row["image"]), caption=row["image_name"], use_container_width=True)
            with action_col:
                if st.button(t("delete"), key=f"delete_{row['id']}"):
                    delete_prediction(row["id"])
                    st.rerun()
    if st.button(f"🗑️ {t('clear_history')}", key="ask_clear_history"):
        st.session_state["confirm_clear_history"] = True
    if st.session_state.get("confirm_clear_history"):
        st.warning("This permanently removes all locally saved prediction records.")
        confirm_col, cancel_col = st.columns(2)
        with confirm_col:
            if st.button("Confirm clear history", type="primary"):
                clear_predictions()
                st.session_state["confirm_clear_history"] = False
                st.rerun()
        with cancel_col:
            if st.button("Cancel"):
                st.session_state["confirm_clear_history"] = False
                st.rerun()


def disease_information_page():
    st.title(f"🌱 {t('Disease Information')}")
    st.caption(t("education_intro"))
    st.image(
        "https://images.unsplash.com/photo-1500595046743-cd271d694d30?auto=format&fit=crop&w=1400&q=80",
        caption="Cattle in a pasture · illustrative image",
        use_container_width=True,
    )
    healthy, lumpy = st.columns(2)
    with healthy:
        st.markdown(
            f"""<div class="content-card"><h2>🌿 {html.escape(t('healthy_info'))}</h2>
            <h4>{html.escape(t('healthy_observe'))}</h4><p>{html.escape(t('healthy_observe_text'))}</p>
            <h4>{html.escape(t('healthy_prevent'))}</h4><p>{html.escape(t('healthy_prevent_text'))}</p></div>""",
            unsafe_allow_html=True,
        )
    with lumpy:
        st.markdown(
            f"""<div class="content-card"><h2>🟠 {html.escape(t('lsd_info'))}</h2>
            <h4>{html.escape(t('lsd_awareness'))}</h4><p>{html.escape(t('lsd_awareness_text'))}</p>
            <h4>{html.escape(t('lsd_precautions'))}</h4><p>{html.escape(t('lsd_precautions_text'))}</p></div>""",
            unsafe_allow_html=True,
        )
    st.warning(t("no_medicine_warning"))


def analytics_page():
    st.title("📈 Analytics & Model Information")
    records = get_predictions()
    totals = summarize_predictions(records)
    metric_data = load_evaluation_metrics()
    metadata, _ = model_details()
    a, b, c, d = st.columns(4)
    with a:
        metric_card("📊", "Total predictions", totals["total"])
    with b:
        metric_card("🌿", "Healthy results", totals["healthy"])
    with c:
        metric_card("🟠", "Suspected cases", totals["suspected"])
    with d:
        metric_card("🎯", "Test accuracy", f"{metric_data['accuracy']:.1%}" if metric_data else "Not trained")
    left, right = st.columns(2)
    with left:
        st.subheader("Prediction distribution")
        if records:
            counts = pd.DataFrame([
                {"Category": "Healthy", "Count": totals["healthy"]},
                {"Category": "Lumpy Skin Disease", "Count": totals["suspected"]},
            ])
            fig = px.pie(counts, names="Category", values="Count", hole=.56,
                         color="Category", color_discrete_map={"Healthy": "#16a34a", "Lumpy Skin Disease": "#f59e0b"})
            fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), legend_title="")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Prediction distribution appears after real app predictions are recorded.")
    with right:
        st.subheader("Prediction activity")
        if records:
            activity = pd.DataFrame(records)
            activity["date"] = pd.to_datetime(activity["created_at"], utc=True).dt.date
            trend = st.selectbox("Activity interval", ["Weekly", "Monthly"], key="analytics_interval")
            timestamps = pd.to_datetime(activity["date"])
            activity["period"] = timestamps.dt.to_period("W" if trend == "Weekly" else "M").astype(str)
            activity = activity.groupby("period", as_index=False).size().rename(columns={"size": "Predictions"})
            fig = px.bar(activity, x="period", y="Predictions", color_discrete_sequence=["#16a34a"])
            fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), xaxis_title=trend, yaxis_title="Saved predictions")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Activity chart appears after actual predictions are made.")
    st.markdown("### Model architecture")
    if metadata:
        st.write(
            f"**Architecture:** {metadata['architecture']} · **Input:** "
            f"{metadata['image_size'][0]} × {metadata['image_size'][1]} RGB · "
            f"**Classes:** {', '.join(class_label(name) for name in metadata['class_names'])} · "
            f"**Training epochs completed:** {metadata.get('epochs_completed', 'unknown')}"
        )
        with st.expander("Layer overview"):
            if metadata["architecture"] == "cnn":
                st.code("Input (224×224×3) → RandomFlip/Rotation → [Conv2D + BatchNorm + MaxPool] × 3 → GlobalAveragePooling → Dropout → Dense 128 → Softmax (2 classes)")
            else:
                st.code("Input (224×224×3) → MobileNetV2 (ImageNet, frozen backbone) → GlobalAveragePooling → Dropout → Softmax (2 classes)")
    else:
        st.info("No trained model found. Train a model with your labelled dataset to enable image predictions.")
    history_path = ROOT / "model" / "training_history.json"
    if history_path.is_file():
        with history_path.open(encoding="utf-8") as file:
            training_history = json.load(file)
        if training_history.get("accuracy") and training_history.get("val_accuracy"):
            validation_loss = training_history.get("val_loss") or training_history["val_accuracy"]
            best_epoch = min(
                range(len(validation_loss)),
                key=lambda index: validation_loss[index],
            )
            train_col, validation_col = st.columns(2)
            with train_col:
                metric_card("🧠", "Training accuracy (best checkpoint)", f"{training_history['accuracy'][best_epoch]:.1%}")
            with validation_col:
                metric_card("🔎", "Validation accuracy (best checkpoint)", f"{training_history['val_accuracy'][best_epoch]:.1%}")
            st.subheader("Training and validation accuracy")
            accuracy_frame = pd.DataFrame({
                "Epoch": range(1, len(training_history["accuracy"]) + 1),
                "Training": training_history["accuracy"],
                "Validation": training_history["val_accuracy"],
            }).melt(id_vars="Epoch", var_name="Split", value_name="Accuracy")
            history_chart = px.line(
                accuracy_frame, x="Epoch", y="Accuracy", color="Split",
                color_discrete_map={"Training": "#14532d", "Validation": "#16a34a"},
            )
            history_chart.update_layout(margin=dict(t=10, b=10, l=10, r=10), yaxis_tickformat=".0%")
            st.plotly_chart(history_chart, use_container_width=True)
    if metric_data:
        st.markdown("### Held-out test performance")
        st.caption(f"Measured on {metric_data['test_image_count']} real test images. These are evaluation results, not guaranteed field performance.")
        metric_cols = st.columns(4)
        for column, key, label in zip(
            metric_cols,
            ("accuracy", "precision_macro", "recall_macro", "f1_macro"),
            ("Accuracy", "Macro precision", "Macro recall", "Macro F1"),
        ):
            with column:
                metric_card("✓", label, f"{metric_data[key]:.1%}")
        matrix_path = ROOT / "model" / "confusion_matrix.png"
        if matrix_path.is_file():
            st.image(str(matrix_path), caption="Confusion matrix on the held-out test split", width=540)
        with st.expander("Per-class report"):
            st.dataframe(pd.DataFrame(metric_data["classification_report"]).T, use_container_width=True)
    else:
        st.info("Evaluation metrics appear after you train and evaluate a model.")


def about_page():
    st.title("ℹ️ About CattleCare AI")
    st.markdown(
        """<div class="content-card"><h2>Project objective</h2>
        <p>CattleCare AI is an educational, local-first demonstration for preliminary image screening of healthy cattle and possible Lumpy Skin Disease. It is not a diagnostic tool or a substitute for professional veterinary care.</p>
        <h3>How it works</h3><p>A labelled image dataset trains a convolutional neural network or a MobileNetV2 transfer-learning classifier. Uploaded images use the same 224 × 224 RGB preprocessing as training. Predictions and confidence values are saved in a local SQLite database. Evaluation is reported from a separate held-out test split.</p>
        <h3>Technology</h3><p>Python · TensorFlow / Keras · Streamlit · OpenCV · Pillow · NumPy · Pandas · scikit-learn · Plotly · SQLite</p>
        <h3>Limitations and responsible use</h3><p>Image quality, lighting, viewpoint, breed and dataset coverage can affect results. Confidence is not certainty. The model may miss disease or flag a similar-looking condition. Seek a veterinarian for any concern; follow local animal-health guidance. The application does not prescribe medicine or dosage.</p></div>""",
        unsafe_allow_html=True,
    )
    st.markdown("### Dataset sources and labelling")
    st.write(
        "Use images only when their labels and permitted use are clear. Consult veterinary universities, "
        "government animal-health departments and established research datasets; verify licensing and "
        "the clinical label with a qualified source. Do not use images from the same animal or capture "
        "session across training, validation and test splits."
    )


def settings_page(language):
    st.title(f"⚙️ {t('Settings')}")
    st.write(f"Interface language: **{language}**")
    st.info("Choose English, Kannada or Hindi in the sidebar. Speech playback uses the browser speech engine; available voices depend on the device and browser.")
    st.markdown("Prediction records, including uploaded image bytes, are stored locally in `database/cattlecare.db`.")
    if st.button("Delete all local prediction data"):
        st.session_state["confirm_settings_clear"] = True
    if st.session_state.get("confirm_settings_clear"):
        st.warning("This permanently deletes prediction history and saved image copies.")
        left, right = st.columns(2)
        with left:
            if st.button("Confirm delete local data", type="primary"):
                clear_predictions()
                st.session_state["confirm_settings_clear"] = False
                st.success("Local prediction history cleared.")
                st.rerun()
        with right:
            if st.button("Keep my data"):
                st.session_state["confirm_settings_clear"] = False
                st.rerun()


def main():
    initialize_database()
    install_styles()
    with st.sidebar:
        logo_svg = quote((ROOT / "assets" / "logo.svg").read_text(encoding="utf-8"))
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:.55rem;padding:.65rem .3rem 1.1rem"><img src="data:image/svg+xml,{logo_svg}" width="48" height="48" alt="CattleCare AI logo"><div><div style="font-size:1.35rem;font-weight:800;font-family:Manrope,sans-serif">CATTLECARE <span style="color:#86efac">AI</span></div><div style="font-size:.72rem;opacity:.75">Smart cattle health monitoring</div></div></div>',
            unsafe_allow_html=True,
        )
        language = st.selectbox(
            t("language"), list(TRANSLATIONS),
            index=list(TRANSLATIONS).index(st.session_state.get("language", "English")),
        )
        st.session_state["language"] = language
        st.markdown("---")
        selected = st.radio(
            "Navigation", NAVIGATION,
            format_func=lambda item: {
                "Dashboard": "⌂  " + t(item),
                "Disease Prediction": "⌕  " + t(item),
                "CSV Risk Prediction": "▦  " + t(item),
                "Prediction History": "▤  " + t(item),
                "Disease Information": "✚  " + t(item),
                "Analytics": "▥  " + t(item),
                "About Project": "ⓘ  " + t(item),
                "Settings": "⚙  " + t(item),
            }[item],
            label_visibility="collapsed",
            key="navigation",
        )
        st.markdown("---")
        st.caption("Preliminary screening only · Consult a veterinarian")
    st.session_state["page"] = selected
    page = selected
    if page == "Dashboard":
        dashboard(language)
    elif page == "Disease Prediction":
        prediction_page(language)
    elif page == "CSV Risk Prediction":
        csv_risk_prediction_page()
    elif page == "Prediction History":
        history_page(language)
    elif page == "Disease Information":
        disease_information_page()
    elif page == "Analytics":
        analytics_page()
    elif page == "About Project":
        about_page()
    else:
        settings_page(language)


if __name__ == "__main__":
    main()

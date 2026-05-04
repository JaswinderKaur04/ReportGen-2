import os
import gc
from datetime import datetime
from io import BytesIO

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches
from google import genai


# -------------------------------------------------
# Gemini API Setup
# -------------------------------------------------
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("Gemini API key not found. Please set GEMINI_API_KEY in your environment.")
    st.stop()

client = genai.Client(api_key=api_key)


# -------------------------------------------------
# Read uploaded file
# -------------------------------------------------
def read_uploaded_file(uploaded_file):
    """Read CSV or Excel file and return DataFrame."""
    file_name = uploaded_file.name.lower()
    
    try:
        if file_name.endswith(".csv"):
            return pd.read_csv(uploaded_file)
        elif file_name.endswith(".xlsx"):
            return pd.read_excel(uploaded_file, engine="openpyxl")
        elif file_name.endswith(".xls"):
            return pd.read_excel(uploaded_file, engine="xlrd")
        else:
            st.error("Unsupported file format. Please upload CSV or Excel file.")
            return None
    except Exception as e:
        st.error(f"Error reading file: {str(e)}")
        return None


# -------------------------------------------------
# Data Cleaning
# -------------------------------------------------
def clean_data(df):
    """Clean data and return cleaned DataFrame with cleaning report."""
    cleaning_report = {}
    
    cleaning_report["Original Rows"] = int(df.shape[0])
    cleaning_report["Original Columns"] = int(df.shape[1])
    
    # Convert datetime columns
    for col in df.columns:
        if df[col].dtype == "object":
            try:
                df[col] = pd.to_datetime(df[col])
            except (ValueError, TypeError):
                pass
    
    cleaning_report["Missing Values Before Cleaning"] = {k: int(v) for k, v in df.isnull().sum().to_dict().items()}
    cleaning_report["Duplicate Rows"] = int(df.duplicated().sum())
    
    # Remove duplicate rows
    df = df.drop_duplicates()
    
    # Fill numeric missing values with mean
    numeric_columns = df.select_dtypes(include="number").columns
    for col in numeric_columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mean())
    
    # Fill text/categorical missing values with "Unknown"
    text_columns = df.select_dtypes(include="object").columns
    for col in text_columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna("Unknown")
    
    # Fill datetime missing values with mode or a default
    datetime_columns = df.select_dtypes(include="datetime").columns
    for col in datetime_columns:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()
            if len(mode_val) > 0:
                df[col] = df[col].fillna(mode_val[0])
            else:
                df[col] = df[col].fillna(df[col].min())
    
    cleaning_report["Missing Values After Cleaning"] = {k: int(v) for k, v in df.isnull().sum().to_dict().items()}
    cleaning_report["Final Rows"] = int(df.shape[0])
    cleaning_report["Final Columns"] = int(df.shape[1])
    
    return df, cleaning_report


# -------------------------------------------------
# Statistical Analysis
# -------------------------------------------------
@st.cache_data
def analyze_data(df):
    """Perform statistical analysis on numeric columns."""
    analysis = {}
    
    numeric_columns = df.select_dtypes(include="number").columns
    
    for col in numeric_columns:
        col_data = df[col].dropna()
        if len(col_data) > 0:
            analysis[col] = {
                "Average": round(float(col_data.mean()), 2),
                "Median": round(float(col_data.median()), 2),
                "Minimum": round(float(col_data.min()), 2),
                "Maximum": round(float(col_data.max()), 2),
                "Total": round(float(col_data.sum()), 2),
                "Standard Deviation": round(float(col_data.std()), 2),
                "Count": int(col_data.count())
            }
    
    return analysis


# -------------------------------------------------
# Outlier Detection
# -------------------------------------------------
@st.cache_data
def detect_outliers(df):
    """Detect outliers using IQR method."""
    outlier_report = {}
    
    numeric_columns = df.select_dtypes(include="number").columns
    
    for col in numeric_columns:
        col_data = df[col].dropna()
        if len(col_data) > 0:
            q1 = col_data.quantile(0.25)
            q3 = col_data.quantile(0.75)
            iqr = q3 - q1
            
            lower_limit = q1 - 1.5 * iqr
            upper_limit = q3 + 1.5 * iqr
            
            outliers = df[(df[col] < lower_limit) | (df[col] > upper_limit)]
            
            outlier_report[col] = {
                "Outlier Count": int(len(outliers)),
                "Lower Limit": round(float(lower_limit), 2),
                "Upper Limit": round(float(upper_limit), 2),
                "Percentage": round(float(len(outliers) / len(col_data) * 100), 2) if len(col_data) > 0 else 0
            }
    
    return outlier_report


# -------------------------------------------------
# Generate Charts
# -------------------------------------------------
def generate_charts(df, chart_type="line"):
    """Generate charts for numeric columns."""
    chart_paths = []
    
    os.makedirs("charts", exist_ok=True)
    
    numeric_columns = df.select_dtypes(include="number").columns
    
    for col in numeric_columns:
        col_data = df[col].dropna()
        if len(col_data) == 0:
            continue
            
        plt.figure(figsize=(10, 5))
        
        if chart_type == "line":
            plt.plot(col_data.values)
            plt.title(f"Trend Chart of {col}")
        elif chart_type == "bar":
            plt.bar(range(len(col_data)), col_data.values)
            plt.title(f"Bar Chart of {col}")
        elif chart_type == "histogram":
            plt.hist(col_data.values, bins=20, edgecolor="black")
            plt.title(f"Histogram of {col}")
        elif chart_type == "box":
            plt.boxplot(col_data.values)
            plt.title(f"Box Plot of {col}")
            plt.ylabel(col)
        
        plt.xlabel("Record Number" if chart_type != "histogram" else "Value")
        plt.ylabel(col)
        plt.grid(True, alpha=0.3)
        
        safe_col_name = col.replace(" ", "_").replace("/", "_").replace("\\", "_")
        chart_path = f"charts/{safe_col_name}_{chart_type}.png"
        
        plt.savefig(chart_path, bbox_inches="tight", dpi=100)
        plt.close()
        
        chart_paths.append(chart_path)
    
    return chart_paths


# -------------------------------------------------
# Generate Report using Gemini
# -------------------------------------------------
def generate_report(
    data_preview,
    cleaning_report,
    analysis,
    outlier_report,
    report_type,
    audience,
    language_style
):
    """Generate AI report using Gemini API."""
    prompt = f"""
You are a professional data analyst.

Create a detailed and formal {report_type} based on the uploaded dataset.

Target Audience:
{audience}

Language Style:
{language_style}

The report must include the following sections:

1. Title
2. Introduction
3. Data Overview
4. Data Cleaning Summary
5. Statistical Analysis
6. Outlier Analysis
7. Key Insights
8. Observations
9. Recommendations
10. Conclusion

Important instructions:
- Use simple, formal, and professional English.
- Do not use very complex words.
- Explain insights clearly.
- Give practical recommendations.
- Make the report suitable for academic/project submission.

Raw Data Preview:
{data_preview}

Data Cleaning Report:
{cleaning_report}

Statistical Analysis:
{analysis}

Outlier Detection Report:
{outlier_report}
"""
    
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return response.text
    except Exception as e:
        st.error(f"Error generating report: {str(e)}")
        return None


# -------------------------------------------------
# Save Report as Word File
# -------------------------------------------------
def save_report_docx(report_text, chart_paths):
    """Save report as Word document."""
    os.makedirs("reports", exist_ok=True)
    
    file_name = f"reports/AI_Generated_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
    
    document = Document()
    
    document.add_heading("AI Generated Formal Report", level=1)
    
    for line in report_text.split("\n"):
        line = line.strip()
        
        if line:
            if line.endswith(":") and len(line) < 100:
                document.add_heading(line, level=2)
            elif line.startswith(("1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.", "10.")):
                document.add_heading(line, level=2)
            else:
                document.add_paragraph(line)
    
    if chart_paths:
        document.add_page_break()
        document.add_heading("Generated Charts", level=1)
        
        for chart in chart_paths:
            try:
                document.add_picture(chart, width=Inches(6))
                document.add_paragraph("")
            except Exception:
                pass
    
    document.save(file_name)
    
    return file_name


# -------------------------------------------------
# Ask Question from Data using Gemini
# -------------------------------------------------
def ask_question_from_data(df, user_question):
    """Ask questions about the data using Gemini API."""
    data_preview = df.head(20).to_string(index=False)
    data_summary = df.describe(include="all").to_string()
    
    prompt = f"""
You are a data analyst.

Answer the user's question based only on the uploaded dataset preview and summary.

Dataset Preview:
{data_preview}

Dataset Summary:
{data_summary}

User Question:
{user_question}

Give a clear, simple, and useful answer.
"""
    
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return response.text
    except Exception as e:
        return f"Error getting answer: {str(e)}"


# -------------------------------------------------
# Clean up old chart files
# -------------------------------------------------
def cleanup_charts():
    """Remove old chart files."""
    charts_dir = "charts"
    if os.path.exists(charts_dir):
        for file in os.listdir(charts_dir):
            file_path = os.path.join(charts_dir, file)
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)
            except Exception:
                pass


# -------------------------------------------------
# Streamlit UI
# -------------------------------------------------
st.set_page_config(
    page_title="AI Report Generator",
    layout="wide"
)

st.title("AI-Driven Automated Data Analysis and Report Generation System")

st.write(
    "Upload CSV or Excel data, clean it automatically, analyze it, detect outliers, "
    "generate charts, create a formal AI report, and ask questions from your data."
)

# Sidebar options
st.sidebar.header("Report Settings")

report_type = st.sidebar.selectbox(
    "Select Report Type",
    [
        "Business Report",
        "Academic Report",
        "IoT Sensor Report",
        "Sales Report",
        "Student Performance Report",
        "Financial Report",
        "General Data Analysis Report"
    ]
)

audience = st.sidebar.selectbox(
    "Select Target Audience",
    [
        "Teacher",
        "Manager",
        "Client",
        "Student",
        "Technical Team",
        "Project Evaluator"
    ]
)

language_style = st.sidebar.selectbox(
    "Select Language Style",
    [
        "Simple English",
        "Formal English",
        "Technical English",
        "Academic English"
    ]
)

chart_type = st.sidebar.selectbox(
    "Select Chart Type",
    ["line", "bar", "histogram", "box"]
)

uploaded_file = st.file_uploader(
    "Upload CSV or Excel File",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is not None:
    try:
        # Clean up old charts
        cleanup_charts()
        
        df = read_uploaded_file(uploaded_file)
        
        if df is None:
            st.stop()
        
        # Store in session state
        st.session_state["df"] = df
        
        st.subheader("Original Uploaded Data")
        st.dataframe(df)
        
        # Column selection
        st.sidebar.subheader("Column Selection")
        all_columns = df.columns.tolist()
        selected_columns = st.sidebar.multiselect(
            "Select columns to analyze",
            all_columns,
            default=all_columns
        )
        
        if selected_columns:
            df = df[selected_columns]
        
        # Cleaning
        cleaned_df, cleaning_report = clean_data(df)
        
        st.subheader("Cleaned Data")
        st.dataframe(cleaned_df)
        
        st.subheader("Data Cleaning Report")
        st.json(cleaning_report)
        
        # Analysis
        analysis = analyze_data(cleaned_df)
        
        st.subheader("Statistical Analysis")
        if analysis:
            st.json(analysis)
        else:
            st.warning("No numeric columns found for statistical analysis.")
        
        # Outlier Detection
        outlier_report = detect_outliers(cleaned_df)
        
        st.subheader("Outlier Detection Report")
        if outlier_report:
            st.json(outlier_report)
        else:
            st.warning("No numeric columns found for outlier detection.")
        
        # Charts
        st.subheader("Auto Generated Charts")
        chart_paths = generate_charts(cleaned_df, chart_type)
        
        if chart_paths:
            for chart in chart_paths:
                st.image(chart)
        else:
            st.warning("No numeric columns found for chart generation.")
        
        # Generate Report
        st.subheader("Generate Formal Report")
        
        if st.button("Generate AI Report"):
            data_preview = cleaned_df.head(10).to_string(index=False)
            
            with st.spinner("Generating report using LLM..."):
                report = generate_report(
                    data_preview,
                    cleaning_report,
                    analysis,
                    outlier_report,
                    report_type,
                    audience,
                    language_style
                )
            
            if report:
                st.subheader("Generated AI Report")
                st.write(report)
                
                file_path = save_report_docx(report, chart_paths)
                
                with open(file_path, "rb") as file:
                    st.download_button(
                        label="Download Report as Word File",
                        data=file,
                        file_name=os.path.basename(file_path),
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                    )
        
        # Chat with Data
        st.subheader("Chat with Your Data")
        
        user_question = st.text_input("Ask any question about your uploaded data")
        
        if st.button("Ask AI"):
            if user_question.strip() == "":
                st.warning("Please enter a question first.")
            else:
                with st.spinner("Thinking..."):
                    answer = ask_question_from_data(cleaned_df, user_question)
                
                st.write(answer)
    
    except Exception as e:
        st.error("An error occurred while processing the file.")
        st.exception(e)

else:
    st.info("Please upload a CSV or Excel file to start.")

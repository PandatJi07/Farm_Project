
from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.db.models import Avg, Sum
from django.contrib.auth.decorators import login_required, user_passes_test

from .models import FarmProduction
from .forms import UploadFileForm

import csv
import pandas as pd
import os

# Machine Learning Imports
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder



# LOAD & PREPARE DATASET
# Get base directory and dataset path safely
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
file_path = os.path.join(BASE_DIR, 'farm', 'farm_data.csv')

# Load dataset
df = pd.read_csv(file_path)

# Convert Yes/No irrigation into numeric (1/0)
df['irrigation_used'] = df['irrigation_used'].map({'Yes': 1, 'No': 0})

# Encode categorical columns (crop & province)
le_crop = LabelEncoder()
le_province = LabelEncoder()

df['crop_encoded'] = le_crop.fit_transform(df['crop_type'])
df['province_encoded'] = le_province.fit_transform(df['province'])

# Create target variable (success = 1 if yield > 3000)
df['success'] = df['average_yield_kg_per_hectare'].apply(
    lambda x: 1 if x > 3000 else 0
)

# Define features (inputs) and target (output)
X = df[['avg_rainfall_mm', 'avg_temperature_c', 'irrigation_used',
        'crop_encoded', 'province_encoded']]
y = df['success']

# Train Decision Tree model
model = DecisionTreeClassifier()
model.fit(X, y)



# HOME PAGE (DASHBOARD)

def index(request):
    # Total number of records
    total_records = FarmProduction.objects.count()

    # Average yield
    avg_yield = FarmProduction.objects.aggregate(
        Avg('average_yield_kg_per_hectare')
    )['average_yield_kg_per_hectare__avg']

    # Latest year data
    latest = FarmProduction.objects.order_by('-year').first()
    latest_year = latest.year if latest else None

    # Total farm value
    total_value = FarmProduction.objects.aggregate(
        Sum('total_farm_value_dollars')
    )['total_farm_value_dollars__sum']

    # Best crop based on highest total value
    best_crop_data = FarmProduction.objects.values('crop_type').annotate(
        total=Sum('total_farm_value_dollars')
    ).order_by('-total').first()

    best_crop = best_crop_data['crop_type'] if best_crop_data else "N/A"

    return render(request, 'farm/index.html', {
        'total_records': total_records,
        'avg_yield': round(avg_yield, 1) if avg_yield else 0,
        'latest_year': latest_year,
        'total_value': f"${total_value:,.0f}" if total_value else 0,
        'best_crop': best_crop
    })



# CHART PAGE

def charts_view(request):
    crops = FarmProduction.objects.values_list('crop_type', flat=True).distinct()
    provinces = FarmProduction.objects.values_list('province', flat=True).distinct()

    return render(request, 'farm/charts.html', {
        'crops': crops,
        'provinces': provinces
    })


# TREND API (LINE CHART)

def api_trend(request):
    crop = request.GET.get('crop')
    province = request.GET.get('province')

    data = FarmProduction.objects.all()

    # Apply filters if selected
    if crop:
        data = data.filter(crop_type=crop)
    if province:
        data = data.filter(province=province)

    # Group by year and calculate average yield
    result = data.values('year').annotate(
        avg_yield=Avg('average_yield_kg_per_hectare')
    ).order_by('year')

    # Prepare response
    labels = [str(d['year']) for d in result]
    values = [d['avg_yield'] for d in result]

    return JsonResponse({'labels': labels, 'values': values})



#  CROP VALUE API (BAR CHART)

def api_crop_value(request):
    province = request.GET.get('province')

    data = FarmProduction.objects.all()

    # Filter by province if provided
    if province:
        data = data.filter(province=province)

    # Group by crop and sum total value
    data = data.values('crop_type').annotate(
        total=Sum('total_farm_value_dollars')
    )

    labels = [d['crop_type'] for d in data]
    values = [d['total'] for d in data]

    return JsonResponse({'labels': labels, 'values': values})


# COMPARISON PAGE

def comparison_view(request):
    crops = FarmProduction.objects.values_list('crop_type', flat=True).distinct()
    provinces = FarmProduction.objects.values_list('province', flat=True).distinct()

    return render(request, 'farm/comparison.html', {
        'crops': crops,
        'provinces': provinces
    })



# COMPARISON API

def api_compare(request):
    p1 = request.GET.get('p1')
    p2 = request.GET.get('p2')
    c1 = request.GET.get('c1')
    c2 = request.GET.get('c2')
    metric = request.GET.get('metric')

    data1 = FarmProduction.objects.filter(province=p1, crop_type=c1)
    data2 = FarmProduction.objects.filter(province=p2, crop_type=c2)

    # Select metric dynamically
    if metric == "value":
        val1 = data1.aggregate(Sum('total_farm_value_dollars'))['total_farm_value_dollars__sum']
        val2 = data2.aggregate(Sum('total_farm_value_dollars'))['total_farm_value_dollars__sum']

    elif metric == "yield":
        val1 = data1.aggregate(Avg('average_yield_kg_per_hectare'))['average_yield_kg_per_hectare__avg']
        val2 = data2.aggregate(Avg('average_yield_kg_per_hectare'))['average_yield_kg_per_hectare__avg']

    elif metric == "rainfall":
        val1 = data1.aggregate(Avg('avg_rainfall_mm'))['avg_rainfall_mm__avg']
        val2 = data2.aggregate(Avg('avg_rainfall_mm'))['avg_rainfall_mm__avg']

    elif metric == "temperature":
        val1 = data1.aggregate(Avg('avg_temperature_c'))['avg_temperature_c__avg']
        val2 = data2.aggregate(Avg('avg_temperature_c'))['avg_temperature_c__avg']

    else:
        val1 = val2 = 0

    return JsonResponse({
        "labels": [f"{p1} - {c1}", f"{p2} - {c2}"],
        "values": [val1 or 0, val2 or 0]
    })


# PREDICTION PAGE

def prediction_view(request):
    crops = FarmProduction.objects.values_list('crop_type', flat=True).distinct()
    provinces = FarmProduction.objects.values_list('province', flat=True).distinct()

    return render(request, 'farm/prediction.html', {
        'crops': crops,
        'provinces': provinces
    })


#  PREDICTION API

def predict_crop(request):
    try:
        # Get user inputs
        crop = request.GET.get('crop')
        province = request.GET.get('province')
        rainfall = float(request.GET.get('rainfall') or 100)
        temperature = float(request.GET.get('temperature') or 15)
        irrigation = int(request.GET.get('irrigation') or 1)

        # Encode inputs
        crop_val = le_crop.transform([crop])[0]
        province_val = le_province.transform([province])[0]

        # Predict
        result = model.predict([[rainfall, temperature, irrigation, crop_val, province_val]])

        prediction = "✅ High Success" if result[0] == 1 else "❌ Low Success"

        return JsonResponse({'result': prediction})

    except Exception:
        return JsonResponse({'result': 'Error in prediction'})



#  ADMIN CHECK FUNCTION

def is_admin(user):
    return user.is_superuser


#  CSV UPLOAD (ADMIN ONLY)
@user_passes_test(is_admin)
def upload_csv(request):
    form = UploadFileForm()

    if request.method == 'POST':
        file = request.FILES.get('file')

        if not file:
            return redirect('farm:index')

        try:
            # Read CSV
            data = file.read().decode('utf-8').splitlines()
            reader = csv.DictReader(data)

            temp_data = []

            # Validate and store rows
            for row in reader:
                try:
                    obj = FarmProduction(
                        year=int(row.get('year', 0)),
                        province=row.get('province', ''),
                        crop_type=row.get('crop_type', ''),
                        average_yield_kg_per_hectare=float(row.get('average_yield_kg_per_hectare') or 0),
                        total_farm_value_dollars=float(row.get('total_farm_value_dollars') or 0),
                        avg_rainfall_mm=float(row.get('avg_rainfall_mm') or 0),
                        avg_temperature_c=float(row.get('avg_temperature_c') or 0),
                        irrigation_used=row.get('irrigation_used', 'No')
                    )
                    temp_data.append(obj)
                except:
                    continue

            # Replace old data only if valid rows exist
            if temp_data:
                FarmProduction.objects.all().delete()
                FarmProduction.objects.bulk_create(temp_data)

            return redirect('farm:index')

        except:
            pass

    return render(request, 'farm/upload.html', {'form': form})
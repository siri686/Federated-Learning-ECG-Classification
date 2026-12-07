from django.shortcuts import render, redirect
from django.conf import settings
from django.urls import reverse
from django.http import FileResponse, Http404

from .db import *

import os
import sys
import json
import hashlib
import subprocess
from pathlib import Path
from collections import Counter

import pandas as pd
import numpy as np
import tensorflow as tf
from PIL import Image

# INDEX

def index(request):
    return render(request, "index.html")


# ADMIN

def admin_login(request):

    if request.method == "POST":

        username = request.POST.get("username")
        password = request.POST.get("password")

        if username == "admin" and password == "admin":

            request.session["admin"] = username

            return redirect("admin_home")

    return render(request, "admin_login.html")


def admin_home(request):

    if "admin" not in request.session:
        return redirect("admin_login")

    return render(request, "admin_home.html")


def admin_view_feedbacks(request):

    if "admin" not in request.session:
        return redirect("admin_login")

    query = "SELECT * FROM feedback"

    cursor.execute(query)

    feedbacks = cursor.fetchall()

    context = {
        "feedbacks": feedbacks
    }

    return render(request, "admin_view_feedbacks.html", context)



def verify_feedback(request, feedback_id):

    if "admin" not in request.session:
        return redirect("admin_login")

    query = """
    UPDATE feedback
    SET status='Verified'
    WHERE id=%s
    """

    cursor.execute(query, (feedback_id,))

    mydb.commit()

    return redirect("admin_view_feedbacks")

def admin_dataset_image(
    request,
    client,
    split,
    class_name,
    filename
):


    if "admin" not in request.session:
        raise Http404("Unauthorized")



    allowed_clients = {
        "client_A",
        "client_B"
    }

    allowed_splits = {
        "train",
        "test"
    }

    allowed_classes = {
        "Abnormal",
        "Normal"
    }

    if client not in allowed_clients:
        raise Http404("Invalid client")

    if split not in allowed_splits:
        raise Http404("Invalid dataset split")

    if class_name not in allowed_classes:
        raise Http404("Invalid class")



    dataset_dir = Path("dataset").resolve()

    image_path = (
        dataset_dir /
        client /
        split /
        class_name /
        filename
    ).resolve()



    try:

        image_path.relative_to(
            dataset_dir
        )

    except ValueError:

        raise Http404(
            "Invalid image path"
        )



    if not image_path.exists():

        raise Http404(
            "Image not found"
        )

    if not image_path.is_file():

        raise Http404(
            "Invalid image"
        )



    return FileResponse(
        open(image_path, "rb")
    )

def admin_view_dataset(request):



    if "admin" not in request.session:
        return redirect("admin_login")



    dataset_dir = Path("dataset")

    if not dataset_dir.exists():
        return render(
            request,
            "admin_view_dataset.html",
            {
                "error": "Dataset directory not found."
            }
        )



    clients = [
        "client_A",
        "client_B"
    ]

    splits = [
        "train",
        "test"
    ]

    classes = [
        "Abnormal",
        "Normal"
    ]

    image_extensions = {
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff",
        ".webp"
    }



    total_images = 0
    total_size_bytes = 0

    global_class_counts = {
        "Abnormal": 0,
        "Normal": 0
    }

    global_split_counts = {
        "train": 0,
        "test": 0
    }

    format_counter = Counter()

    dimension_counter = Counter()

    all_file_hashes = {}

    duplicate_files = []



    client_stats = []



    client_previews = {}



    for client in clients:

        client_dir = dataset_dir / client

        client_total = 0
        client_size_bytes = 0

        client_class_counts = {
            "Abnormal": 0,
            "Normal": 0
        }

        client_split_counts = {
            "train": 0,
            "test": 0
        }

        client_formats = Counter()

        client_dimensions = Counter()

        client_previews[client] = {
            "train": {
                "Abnormal": [],
                "Normal": []
            },
            "test": {
                "Abnormal": [],
                "Normal": []
            }
        }



        for split in splits:

            split_dir = client_dir / split

            if not split_dir.exists():
                continue



            for class_name in classes:

                class_dir = split_dir / class_name

                if not class_dir.exists():
                    continue

                files = sorted(
                    [
                        file
                        for file in class_dir.iterdir()
                        if file.is_file()
                        and file.suffix.lower()
                        in image_extensions
                    ]
                )



                count = len(files)

                client_class_counts[class_name] += count

                client_split_counts[split] += count

                client_total += count

                global_class_counts[class_name] += count

                global_split_counts[split] += count

                total_images += count



                for index, file in enumerate(files):

                    try:

                        file_size = file.stat().st_size

                        client_size_bytes += file_size

                        total_size_bytes += file_size

                        extension = (
                            file.suffix.lower()
                            .replace(".", "")
                            .upper()
                        )

                        client_formats[extension] += 1

                        format_counter[extension] += 1



                        with Image.open(file) as img:

                            width, height = img.size

                            dimension = (
                                f"{width} × {height}"
                            )

                            client_dimensions[
                                dimension
                            ] += 1

                            dimension_counter[
                                dimension
                            ] += 1



                        file_hash = hashlib.md5(
                            file.read_bytes()
                        ).hexdigest()

                        if file_hash in all_file_hashes:

                            duplicate_files.append({

                                "hash":
                                    file_hash,

                                "file_1":
                                    str(
                                        all_file_hashes[
                                            file_hash
                                        ]
                                    ),

                                "file_2":
                                    str(file)

                            })

                        else:

                            all_file_hashes[
                                file_hash
                            ] = file

                    except Exception:

                        continue



                preview_files = files[:8]

                for file in preview_files:

                    client_previews[
                        client
                    ][
                        split
                    ][
                        class_name
                    ].append({

                        "name":
                            file.name,

                        "url":
                            reverse(
                                "admin_dataset_image",
                                kwargs={
                                    "client":
                                        client,
                                    "split":
                                        split,
                                    "class_name":
                                        class_name,
                                    "filename":
                                        file.name
                                }
                            )

                    })



        train_count = client_split_counts["train"]

        test_count = client_split_counts["test"]



        abnormal_count = client_class_counts["Abnormal"]

        normal_count = client_class_counts["Normal"]

        abnormal_percentage = (

            (
                abnormal_count /
                client_total
            ) * 100

            if client_total > 0

            else 0

        )

        normal_percentage = (

            (
                normal_count /
                client_total
            ) * 100

            if client_total > 0

            else 0

        )

        train_percentage = (

            (
                train_count /
                client_total
            ) * 100

            if client_total > 0

            else 0

        )

        test_percentage = (

            (
                test_count /
                client_total
            ) * 100

            if client_total > 0

            else 0

        )



        client_stats.append({

            "name":
                client,

            "total":
                client_total,

            "train":
                train_count,

            "test":
                test_count,

            "abnormal":
                abnormal_count,

            "normal":
                normal_count,

            "abnormal_percentage":
                round(
                    abnormal_percentage,
                    2
                ),

            "normal_percentage":
                round(
                    normal_percentage,
                    2
                ),

            "train_percentage":
                round(
                    train_percentage,
                    2
                ),

            "test_percentage":
                round(
                    test_percentage,
                    2
                ),

            "size_mb":
                round(
                    client_size_bytes /
                    (1024 * 1024),
                    2
                ),

            "formats":
                dict(client_formats),

            "dimensions":
                dict(client_dimensions)

        })



    global_abnormal_percentage = (

        (
            global_class_counts["Abnormal"] /
            total_images
        ) * 100

        if total_images > 0

        else 0

    )

    global_normal_percentage = (

        (
            global_class_counts["Normal"] /
            total_images
        ) * 100

        if total_images > 0

        else 0

    )

    global_train_percentage = (

        (
            global_split_counts["train"] /
            total_images
        ) * 100

        if total_images > 0

        else 0

    )

    global_test_percentage = (

        (
            global_split_counts["test"] /
            total_images
        ) * 100

        if total_images > 0

        else 0

    )



    if total_images > 0:

        imbalance_difference = abs(

            global_class_counts["Abnormal"] -
            global_class_counts["Normal"]

        )

        imbalance_percentage = (

            imbalance_difference /
            total_images
        ) * 100

    else:

        imbalance_difference = 0
        imbalance_percentage = 0



    most_common_dimension = (

        dimension_counter.most_common(1)[0][0]

        if dimension_counter

        else "N/A"

    )



    most_common_format = (

        format_counter.most_common(1)[0][0]

        if format_counter

        else "N/A"

    )



    total_size_mb = (

        total_size_bytes /
        (1024 * 1024)

    )

    total_size_gb = (

        total_size_bytes /
        (1024 * 1024 * 1024)

    )



    context = {



        "client_stats":
            client_stats,



        "client_previews":
            client_previews,



        "total_images":
            total_images,

        "total_size_mb":
            round(
                total_size_mb,
                2
            ),

        "total_size_gb":
            round(
                total_size_gb,
                3
            ),

        "train_images":
            global_split_counts["train"],

        "test_images":
            global_split_counts["test"],

        "abnormal_images":
            global_class_counts["Abnormal"],

        "normal_images":
            global_class_counts["Normal"],



        "abnormal_percentage":
            round(
                global_abnormal_percentage,
                2
            ),

        "normal_percentage":
            round(
                global_normal_percentage,
                2
            ),

        "train_percentage":
            round(
                global_train_percentage,
                2
            ),

        "test_percentage":
            round(
                global_test_percentage,
                2
            ),



        "formats":
            dict(format_counter),



        "dimensions":
            dict(dimension_counter),

        "most_common_dimension":
            most_common_dimension,

        "most_common_format":
            most_common_format,



        "duplicate_count":
            len(duplicate_files),

        "duplicate_files":
            duplicate_files[:50],



        "imbalance_difference":
            imbalance_difference,

        "imbalance_percentage":
            round(
                imbalance_percentage,
                2
            )

    }

    return render(
        request,
        "admin_view_dataset.html",
        context
    )


def admin_federated_train(request):



    if "admin" not in request.session:
        return redirect("admin_login")




    base_dir = Path(settings.BASE_DIR)

    model_dir = (
        base_dir /
        "model" /
        "global"
    )

    static_dir = (
        base_dir /
        "static" /
        "global"
    )

    federated_script = (
        base_dir /
        "federated.py"
    )




    required_model_files = [

        "global_fedavg_efficientnetb0.keras",

        "global_metrics.csv",

        "global_metrics.json",

        "global_classification_report.csv",

        "fedavg_configuration.json",

        "client_A_classification_report.csv",

        "client_B_classification_report.csv"

    ]




    required_static_files = [

        "global_confusion_matrix.png",

        "global_roc_curve.png",

        "client_A_confusion_matrix.png",

        "client_A_roc_curve.png",

        "client_B_confusion_matrix.png",

        "client_B_roc_curve.png"

    ]




    model_exists = (

        model_dir.exists()

        and all(

            (
                model_dir /
                file
            ).exists()

            for file in required_model_files

        )

    )


    static_exists = (

        static_dir.exists()

        and all(

            (
                static_dir /
                file
            ).exists()

            for file in required_static_files

        )

    )


    training_exists = (

        model_exists
        and static_exists

    )




    if request.method == "POST":



        if not federated_script.exists():

            return render(
                request,
                "admin_federated_train.html",
                {
                    "error":
                        "federated.py not found.",

                    "training_exists":
                        training_exists
                }
            )




        client_a_model = (

            base_dir /
            "model" /
            "client_A" /
            "best_client_A_efficientnetb0.keras"

        )


        if not client_a_model.exists():

            return render(
                request,
                "admin_federated_train.html",
                {

                    "error":
                        "Client A model not found. "
                        "Please train Client A first.",

                    "training_exists":
                        training_exists

                }
            )




        client_b_model = (

            base_dir /
            "model" /
            "client_B" /
            "best_client_B_efficientnetb0.keras"

        )


        if not client_b_model.exists():

            return render(
                request,
                "admin_federated_train.html",
                {

                    "error":
                        "Client B model not found. "
                        "Please train Client B first.",

                    "training_exists":
                        training_exists

                }
            )


        try:



            result = subprocess.run(

                [
                    sys.executable,
                    str(federated_script)
                ],

                cwd=str(base_dir),

                capture_output=True,

                text=True,

                timeout=7200

            )




            if result.returncode != 0:

                return render(
                    request,
                    "admin_federated_train.html",
                    {

                        "error":
                            "Federated Learning training failed.",

                        "training_output":
                            result.stdout,

                        "training_error":
                            result.stderr,

                        "training_exists":
                            False

                    }
                )




            training_exists = True


        except subprocess.TimeoutExpired:

            return render(
                request,
                "admin_federated_train.html",
                {

                    "error":
                        "Federated Learning exceeded "
                        "the 2-hour timeout.",

                    "training_exists":
                        False

                }
            )


        except Exception as e:

            return render(
                request,
                "admin_federated_train.html",
                {

                    "error":
                        f"Federated Learning error: {str(e)}",

                    "training_exists":
                        False

                }
            )




    if not training_exists:

        return render(
            request,
            "admin_federated_train.html",
            {

                "training_exists":
                    False,

                "model_exists":
                    model_exists,

                "static_exists":
                    static_exists

            }
        )




    global_metrics = {}

    metrics_file = (
        model_dir /
        "global_metrics.json"
    )

    try:

        with open(
            metrics_file,
            "r"
        ) as file:

            global_metrics = json.load(file)

    except Exception:

        global_metrics = {}




    fedavg_configuration = {}

    configuration_file = (
        model_dir /
        "fedavg_configuration.json"
    )

    try:

        with open(
            configuration_file,
            "r"
        ) as file:

            fedavg_configuration = json.load(file)

    except Exception:

        fedavg_configuration = {}




    client_a_report = []

    client_a_report_file = (
        model_dir /
        "client_A_classification_report.csv"
    )

    try:

        report_df = pd.read_csv(
            client_a_report_file
        )

        client_a_report = (

            report_df
            .fillna("")
            .round(4)
            .to_dict(
                orient="records"
            )

        )

    except Exception:

        client_a_report = []




    client_b_report = []

    client_b_report_file = (
        model_dir /
        "client_B_classification_report.csv"
    )

    try:

        report_df = pd.read_csv(
            client_b_report_file
        )

        client_b_report = (

            report_df
            .fillna("")
            .round(4)
            .to_dict(
                orient="records"
            )

        )

    except Exception:

        client_b_report = []



    global_classification_report = []

    global_report_file = (
        model_dir /
        "global_classification_report.csv"
    )

    try:

        report_df = pd.read_csv(
            global_report_file
        )

        global_classification_report = (

            report_df
            .fillna("")
            .round(4)
            .to_dict(
                orient="records"
            )

        )

    except Exception:

        global_classification_report = []




    global_confusion_matrix_image = (
        "global/global_confusion_matrix.png"
    )

    global_roc_curve_image = (
        "global/global_roc_curve.png"
    )




    client_a_confusion_matrix_image = (
        "global/client_A_confusion_matrix.png"
    )

    client_a_roc_curve_image = (
        "global/client_A_roc_curve.png"
    )




    client_b_confusion_matrix_image = (
        "global/client_B_confusion_matrix.png"
    )

    client_b_roc_curve_image = (
        "global/client_B_roc_curve.png"
    )




    context = {

        "training_exists":
            True,


        "global_metrics":
            global_metrics,


        "fedavg_configuration":
            fedavg_configuration,


        "client_a_report":
            client_a_report,


        "client_b_report":
            client_b_report,


        "global_classification_report":
            global_classification_report,


        "global_confusion_matrix_image":
            global_confusion_matrix_image,

        "global_roc_curve_image":
            global_roc_curve_image,

        "client_a_confusion_matrix_image":
            client_a_confusion_matrix_image,

        "client_a_roc_curve_image":
            client_a_roc_curve_image,

        "client_b_confusion_matrix_image":
            client_b_confusion_matrix_image,

        "client_b_roc_curve_image":
            client_b_roc_curve_image

    }


    return render(
        request,
        "admin_federated_train.html",
        context
    )

#client_a 
def client_a_login(request):

    if request.method == "POST":

        username = request.POST.get("username")
        password = request.POST.get("password")

        if username == "client_a" and password == "client_a":

            request.session["client_a"] = username

            return redirect("client_a_home")

        return render(
            request,
            "client_a_login.html",
            {
                "error": "Invalid username or password."
            }
        )

    return render(
        request,
        "client_a_login.html"
    )

def client_a_home(request):

    if "client_a" not in request.session:
        return redirect("client_a_login")

    return render(
        request,
        "client_a_home.html"
    )



def client_a_view_dataset(request):


    if "client_a" not in request.session:
        return redirect("client_a_login")


    dataset_dir = (
        Path(settings.BASE_DIR)
        / "dataset"
        / "client_A"
    )


    if not dataset_dir.exists():

        return render(
            request,
            "client_a_view_dataset.html",
            {
                "error":
                    "Client A dataset directory not found."
            }
        )



    splits = [
        "train",
        "test"
    ]

    classes = [
        "Abnormal",
        "Normal"
    ]

    image_extensions = {
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff",
        ".webp"
    }



    total_images = 0

    total_size_bytes = 0

    class_counts = {
        "Abnormal": 0,
        "Normal": 0
    }

    split_counts = {
        "train": 0,
        "test": 0
    }

    format_counter = Counter()

    dimension_counter = Counter()

    all_file_hashes = {}

    duplicate_files = []



    client_previews = {

        "train": {
            "Abnormal": [],
            "Normal": []
        },

        "test": {
            "Abnormal": [],
            "Normal": []
        }

    }



    for split in splits:

        split_dir = dataset_dir / split

        if not split_dir.exists():
            continue


        for class_name in classes:

            class_dir = (
                split_dir /
                class_name
            )

            if not class_dir.exists():
                continue



            files = sorted(

                [

                    file

                    for file in class_dir.iterdir()

                    if (
                        file.is_file()
                        and
                        file.suffix.lower()
                        in image_extensions
                    )

                ]

            )



            count = len(files)

            class_counts[class_name] += count

            split_counts[split] += count

            total_images += count


            for file in files:

                try:


                    file_size = file.stat().st_size

                    total_size_bytes += file_size



                    extension = (

                        file.suffix
                        .lower()
                        .replace(
                            ".",
                            ""
                        )
                        .upper()

                    )

                    format_counter[
                        extension
                    ] += 1

                    with Image.open(file) as img:

                        width, height = img.size

                        dimension = (
                            f"{width} × {height}"
                        )

                        dimension_counter[
                            dimension
                        ] += 1



                    file_hash = hashlib.md5(
                        file.read_bytes()
                    ).hexdigest()


                    if file_hash in all_file_hashes:

                        duplicate_files.append({

                            "hash":
                                file_hash,

                            "file_1":
                                str(
                                    all_file_hashes[
                                        file_hash
                                    ]
                                ),

                            "file_2":
                                str(file)

                        })

                    else:

                        all_file_hashes[
                            file_hash
                        ] = file


                except Exception:

                    # Ignore invalid/corrupted image
                    continue


            preview_files = files[:8]


            for file in preview_files:

                client_previews[
                    split
                ][
                    class_name
                ].append({

                    "name":
                        file.name,

                    "url":
                        reverse(
                            "client_a_dataset_image",
                            kwargs={
                                "split":
                                    split,

                                "class_name":
                                    class_name,

                                "filename":
                                    file.name
                            }
                        )

                })



    train_count = split_counts["train"]

    test_count = split_counts["test"]



    abnormal_count = class_counts["Abnormal"]

    normal_count = class_counts["Normal"]



    abnormal_percentage = (

        (
            abnormal_count /
            total_images
        ) * 100

        if total_images > 0

        else 0

    )


    normal_percentage = (

        (
            normal_count /
            total_images
        ) * 100

        if total_images > 0

        else 0

    )



    train_percentage = (

        (
            train_count /
            total_images
        ) * 100

        if total_images > 0

        else 0

    )


    test_percentage = (

        (
            test_count /
            total_images
        ) * 100

        if total_images > 0

        else 0

    )



    imbalance_difference = abs(
        abnormal_count -
        normal_count
    )


    imbalance_percentage = (

        (
            imbalance_difference /
            total_images
        ) * 100

        if total_images > 0

        else 0

    )



    most_common_dimension = (

        dimension_counter.most_common(1)[0][0]

        if dimension_counter

        else "N/A"

    )



    most_common_format = (

        format_counter.most_common(1)[0][0]

        if format_counter

        else "N/A"

    )



    total_size_mb = (

        total_size_bytes /
        (1024 * 1024)

    )


    total_size_gb = (

        total_size_bytes /
        (1024 * 1024 * 1024)

    )



    context = {


        "client":
            "Client A",



        "client_previews":
            client_previews,



        "total_images":
            total_images,

        "total_size_mb":
            round(
                total_size_mb,
                2
            ),

        "total_size_gb":
            round(
                total_size_gb,
                3
            ),

        "train_images":
            train_count,

        "test_images":
            test_count,

        "abnormal_images":
            abnormal_count,

        "normal_images":
            normal_count,


        "abnormal_percentage":
            round(
                abnormal_percentage,
                2
            ),

        "normal_percentage":
            round(
                normal_percentage,
                2
            ),

        "train_percentage":
            round(
                train_percentage,
                2
            ),

        "test_percentage":
            round(
                test_percentage,
                2
            ),



        "formats":
            dict(format_counter),




        "dimensions":
            dict(dimension_counter),

        "most_common_dimension":
            most_common_dimension,

        "most_common_format":
            most_common_format,




        "duplicate_count":
            len(duplicate_files),

        "duplicate_files":
            duplicate_files[:50],



        "imbalance_difference":
            imbalance_difference,

        "imbalance_percentage":
            round(
                imbalance_percentage,
                2
            )

    }




    return render(
        request,
        "client_a_view_dataset.html",
        context
    )



def client_a_dataset_image(
    request,
    split,
    class_name,
    filename
):



    if "client_a" not in request.session:
        raise Http404("Unauthorized")




    allowed_splits = {
        "train",
        "test"
    }

    allowed_classes = {
        "Abnormal",
        "Normal"
    }


    if split not in allowed_splits:

        raise Http404(
            "Invalid dataset split"
        )


    if class_name not in allowed_classes:

        raise Http404(
            "Invalid class"
        )



    dataset_dir = (

        Path(settings.BASE_DIR)
        / "dataset"
        / "client_A"

    ).resolve()




    image_path = (

        dataset_dir
        / split
        / class_name
        / filename

    ).resolve()



    try:

        image_path.relative_to(
            dataset_dir
        )

    except ValueError:

        raise Http404(
            "Invalid image path"
        )




    if not image_path.exists():

        raise Http404(
            "Image not found"
        )


    if not image_path.is_file():

        raise Http404(
            "Invalid image"
        )




    return FileResponse(
        open(
            image_path,
            "rb"
        )
    )

def client_a_dataset_image(
    request,
    split,
    class_name,
    filename
):



    if "client_a" not in request.session:
        raise Http404("Unauthorized")




    allowed_splits = {
        "train",
        "test"
    }

    allowed_classes = {
        "Abnormal",
        "Normal"
    }


    if split not in allowed_splits:
        raise Http404("Invalid dataset split")


    if class_name not in allowed_classes:
        raise Http404("Invalid class")




    dataset_dir = (

        Path("dataset") /
        "client_A"

    ).resolve()


    image_path = (

        dataset_dir /
        split /
        class_name /
        filename

    ).resolve()




    try:

        image_path.relative_to(
            dataset_dir
        )

    except ValueError:

        raise Http404(
            "Invalid image path"
        )




    if not image_path.exists():

        raise Http404(
            "Image not found"
        )


    if not image_path.is_file():

        raise Http404(
            "Invalid image"
        )




    return FileResponse(

        open(
            image_path,
            "rb"
        )

    )


def client_a_train(request):



    if "client_a" not in request.session:
        return redirect("client_a_login")



    base_dir = Path(settings.BASE_DIR)

    model_dir = (
        base_dir /
        "model" /
        "client_A"
    )

    static_dir = (
        base_dir /
        "static" /
        "client_A"
    )

    train_script = (
        base_dir /
        "train_a.py"
    )



    required_model_files = [

        "best_client_A_efficientnetb0.keras",

        "client_A_efficientnetb0_final.keras",

        "client_A_metrics.csv",

        "client_A_metrics.json",

        "classification_report.csv",

        "training_history.csv",

        "model_summary.csv",

        "training_configuration.json"

    ]

    required_static_files = [

        "training_accuracy.png",

        "training_loss.png",

        "confusion_matrix.png",

        "roc_curve.png"

    ]



    model_exists = (
        model_dir.exists()
        and all(
            (
                model_dir /
                file
            ).exists()
            for file in required_model_files
        )
    )

    static_exists = (
        static_dir.exists()
        and all(
            (
                static_dir /
                file
            ).exists()
            for file in required_static_files
        )
    )

    training_exists = (
        model_exists
        and static_exists
    )



    if request.method == "POST":



        if not train_script.exists():

            return render(
                request,
                "client_a_train.html",
                {
                    "error":
                        "train_a.py not found.",
                    "training_exists":
                        training_exists
                }
            )

        try:



            result = subprocess.run(

                [
                    sys.executable,
                    str(train_script)
                ],

                cwd=str(base_dir),

                capture_output=True,

                text=True,

                timeout=7200

            )



            if result.returncode != 0:

                return render(
                    request,
                    "client_a_train.html",
                    {

                        "error":
                            "Client A training failed.",

                        "training_output":
                            result.stdout,

                        "training_error":
                            result.stderr,

                        "training_exists":
                            False

                    }
                )



            training_exists = True

        except subprocess.TimeoutExpired:

            return render(
                request,
                "client_a_train.html",
                {

                    "error":
                        "Training exceeded the 2-hour timeout.",

                    "training_exists":
                        False

                }
            )

        except Exception as e:

            return render(
                request,
                "client_a_train.html",
                {

                    "error":
                        f"Training error: {str(e)}",

                    "training_exists":
                        False

                }
            )



    if not training_exists:

        return render(
            request,
            "client_a_train.html",
            {

                "training_exists":
                    False,

                "model_exists":
                    model_exists,

                "static_exists":
                    static_exists

            }
        )



    metrics = {}

    metrics_file = (
        model_dir /
        "client_A_metrics.json"
    )

    try:

        with open(
            metrics_file,
            "r"
        ) as file:

            metrics = json.load(file)

    except Exception:

        metrics = {}


    training_history = []

    history_file = (
        model_dir /
        "training_history.csv"
    )

    try:

        history_df = pd.read_csv(
            history_file
        )

        training_history = (
            history_df
            .round(6)
            .to_dict(
                orient="records"
            )
        )

    except Exception:

        training_history = []



    classification_report = []

    classification_file = (
        model_dir /
        "classification_report.csv"
    )

    try:

        report_df = pd.read_csv(
            classification_file
        )

        classification_report = (
            report_df
            .fillna("")
            .round(4)
            .to_dict(
                orient="records"
            )
        )

    except Exception:

        classification_report = []



    model_summary = []

    model_summary_file = (
        model_dir /
        "model_summary.csv"
    )

    try:

        summary_df = pd.read_csv(
            model_summary_file
        )

        model_summary = (
            summary_df
            .fillna("")
            .to_dict(
                orient="records"
            )
        )

    except Exception:

        model_summary = []



    configuration = {}

    configuration_file = (
        model_dir /
        "training_configuration.json"
    )

    try:

        with open(
            configuration_file,
            "r"
        ) as file:

            configuration = json.load(
                file
            )

    except Exception:

        configuration = {}



    training_accuracy_image = (
        "client_A/training_accuracy.png"
    )

    training_loss_image = (
        "client_A/training_loss.png"
    )

    confusion_matrix_image = (
        "client_A/confusion_matrix.png"
    )

    roc_curve_image = (
        "client_A/roc_curve.png"
    )



    context = {



        "training_exists":
            True,



        "metrics":
            metrics,



        "training_history":
            training_history,



        "classification_report":
            classification_report,



        "model_summary":
            model_summary,



        "configuration":
            configuration,



        "training_accuracy_image":
            training_accuracy_image,

        "training_loss_image":
            training_loss_image,

        "confusion_matrix_image":
            confusion_matrix_image,

        "roc_curve_image":
            roc_curve_image

    }

    return render(
        request,
        "client_a_train.html",
        context
    )


def client_a_predict(request):



    if "client_a" not in request.session:
        return redirect("client_a_login")


    base_dir = Path(settings.BASE_DIR)

    client_a_model_path = (
        base_dir /
        "model" /
        "client_A" /
        "best_client_A_efficientnetb0.keras"
    )



    if not client_a_model_path.exists():

        return render(
            request,
            "client_a_predict.html",
            {
                "error":
                    "Client A EfficientNetB0 model is not available. "
                    "Please train Client A model first."
            }
        )



    prediction = None
    probability = None
    abnormal_probability = None
    normal_probability = None



    if request.method == "POST":

        uploaded_file = request.FILES.get(
            "ecg_image"
        )


        if not uploaded_file:

            return render(
                request,
                "client_a_predict.html",
                {
                    "error":
                        "Please select an ECG image."
                }
            )



        allowed_extensions = [

            ".png",
            ".jpg",
            ".jpeg",
            ".bmp",
            ".tif",
            ".tiff"

        ]

        file_extension = Path(
            uploaded_file.name
        ).suffix.lower()


        if file_extension not in allowed_extensions:

            return render(
                request,
                "client_a_predict.html",
                {
                    "error":
                        "Invalid image format. "
                        "Please upload PNG, JPG, JPEG, BMP, TIF or TIFF."
                }
            )


        try:



            temp_dir = (
                base_dir /
                "static" /
                "client_A" /
                "prediction"
            )

            temp_dir.mkdir(
                parents=True,
                exist_ok=True
            )


            temp_path = (
                temp_dir /
                uploaded_file.name
            )


            with open(
                temp_path,
                "wb+"
            ) as destination:

                for chunk in uploaded_file.chunks():

                    destination.write(
                        chunk
                    )




            client_a_model = tf.keras.models.load_model(
                client_a_model_path
            )




            image = tf.keras.utils.load_img(

                temp_path,

                target_size=(
                    224,
                    224
                )

            )




            image_array = tf.keras.utils.img_to_array(
                image
            )




            image_array = np.expand_dims(
                image_array,
                axis=0
            )




            y_probability = client_a_model.predict(

                image_array,

                verbose=0

            )[0][0]




            normal_probability = float(
                y_probability
            )

            abnormal_probability = float(
                1 - y_probability
            )



            if y_probability >= 0.5:

                prediction = "Normal"

            else:

                prediction = "Abnormal"



            probability = (

                normal_probability

                if prediction == "Normal"

                else abnormal_probability

            )




            image_url = (

                settings.STATIC_URL +

                "client_A/prediction/" +

                uploaded_file.name

            )



            context = {

                "prediction":
                    prediction,

                "probability":
                    probability,

                "normal_probability":
                    normal_probability,

                "abnormal_probability":
                    abnormal_probability,

                "image_url":
                    image_url

            }


            return render(

                request,

                "client_a_predict.html",

                context

            )


        except Exception as e:

            return render(

                request,

                "client_a_predict.html",

                {

                    "error":
                        f"Prediction error: {str(e)}"

                }

            )




    return render(

        request,

        "client_a_predict.html"

    )

def client_a_feedback(request):

    if "client_a" not in request.session:
        return redirect("client_a_login")

    client_name = request.session["client_a"]

    if request.method == "POST":

        rating = request.POST.get("rating")

        short_note = request.POST.get("short_note")

        query = """
        INSERT INTO feedback
        (user_name, rating, short_note, status)
        VALUES (%s, %s, %s, %s)
        """

        values = (
            client_name,
            rating,
            short_note,
            "Pending"
        )

        cursor.execute(
            query,
            values
        )

        mydb.commit()


    query = """
    SELECT * FROM feedback
    WHERE user_name=%s
    """

    cursor.execute(
        query,
        (client_name,)
    )

    feedbacks = cursor.fetchall()

    context = {
        "feedbacks": feedbacks
    }

    return render(
        request,
        "client_a_feedback.html",
        context
    )

#client_b
def client_b_login(request):

    if request.method == "POST":

        username = request.POST.get("username")
        password = request.POST.get("password")

        if username == "client_b" and password == "client_b":

            request.session["client_b"] = username

            return redirect("client_b_home")

    return render(request, "client_b_login.html")

def client_b_home(request):

    if "client_b" not in request.session:
        return redirect("client_b_login")

    return render(
        request,
        "client_b_home.html"
    )



def client_b_view_dataset(request):




    if "client_b" not in request.session:
        return redirect("client_b_login")



    dataset_dir = (
        Path(settings.BASE_DIR)
        / "dataset"
        / "client_B"
    )

    if not dataset_dir.exists():

        return render(
            request,
            "client_b_view_dataset.html",
            {
                "error":
                    "Client B dataset directory not found."
            }
        )



    splits = [
        "train",
        "test"
    ]

    classes = [
        "Abnormal",
        "Normal"
    ]

    image_extensions = {
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff",
        ".webp"
    }



    total_images = 0

    total_size_bytes = 0

    class_counts = {
        "Abnormal": 0,
        "Normal": 0
    }

    split_counts = {
        "train": 0,
        "test": 0
    }

    format_counter = Counter()

    dimension_counter = Counter()

    all_file_hashes = {}

    duplicate_files = []



    client_previews = {

        "train": {
            "Abnormal": [],
            "Normal": []
        },

        "test": {
            "Abnormal": [],
            "Normal": []
        }

    }



    for split in splits:

        split_dir = dataset_dir / split

        if not split_dir.exists():
            continue

        for class_name in classes:

            class_dir = (
                split_dir /
                class_name
            )

            if not class_dir.exists():
                continue



            files = sorted(
                [
                    file
                    for file in class_dir.iterdir()
                    if (
                        file.is_file()
                        and
                        file.suffix.lower()
                        in image_extensions
                    )
                ]
            )



            count = len(files)

            class_counts[class_name] += count

            split_counts[split] += count

            total_images += count



            for file in files:

                try:



                    file_size = file.stat().st_size

                    total_size_bytes += file_size



                    extension = (
                        file.suffix
                        .lower()
                        .replace(".", "")
                        .upper()
                    )

                    format_counter[
                        extension
                    ] += 1



                    with Image.open(file) as img:

                        width, height = img.size

                        dimension = (
                            f"{width} × {height}"
                        )

                        dimension_counter[
                            dimension
                        ] += 1



                    file_hash = hashlib.md5(
                        file.read_bytes()
                    ).hexdigest()

                    if file_hash in all_file_hashes:

                        duplicate_files.append({

                            "hash":
                                file_hash,

                            "file_1":
                                str(
                                    all_file_hashes[
                                        file_hash
                                    ]
                                ),

                            "file_2":
                                str(file)

                        })

                    else:

                        all_file_hashes[
                            file_hash
                        ] = file

                except Exception:

                    continue



            preview_files = files[:8]

            for file in preview_files:

                client_previews[
                    split
                ][
                    class_name
                ].append({

                    "name":
                        file.name,

                    "url":
                        reverse(
                            "client_b_dataset_image",
                            kwargs={
                                "split":
                                    split,

                                "class_name":
                                    class_name,

                                "filename":
                                    file.name
                            }
                        )

                })



    train_count = split_counts["train"]

    test_count = split_counts["test"]



    abnormal_count = class_counts["Abnormal"]

    normal_count = class_counts["Normal"]



    abnormal_percentage = (

        (
            abnormal_count /
            total_images
        ) * 100

        if total_images > 0

        else 0

    )

    normal_percentage = (

        (
            normal_count /
            total_images
        ) * 100

        if total_images > 0

        else 0

    )



    train_percentage = (

        (
            train_count /
            total_images
        ) * 100

        if total_images > 0

        else 0

    )

    test_percentage = (

        (
            test_count /
            total_images
        ) * 100

        if total_images > 0

        else 0

    )


    imbalance_difference = abs(
        abnormal_count -
        normal_count
    )

    imbalance_percentage = (

        (
            imbalance_difference /
            total_images
        ) * 100

        if total_images > 0

        else 0

    )



    most_common_dimension = (

        dimension_counter.most_common(1)[0][0]

        if dimension_counter

        else "N/A"

    )



    most_common_format = (

        format_counter.most_common(1)[0][0]

        if format_counter

        else "N/A"

    )



    total_size_mb = (
        total_size_bytes /
        (1024 * 1024)
    )

    total_size_gb = (
        total_size_bytes /
        (1024 * 1024 * 1024)
    )




    context = {

        "client":
            "Client B",

        "client_previews":
            client_previews,

        "total_images":
            total_images,

        "total_size_mb":
            round(
                total_size_mb,
                2
            ),

        "total_size_gb":
            round(
                total_size_gb,
                3
            ),

        "train_images":
            train_count,

        "test_images":
            test_count,

        "abnormal_images":
            abnormal_count,

        "normal_images":
            normal_count,

        "abnormal_percentage":
            round(
                abnormal_percentage,
                2
            ),

        "normal_percentage":
            round(
                normal_percentage,
                2
            ),

        "train_percentage":
            round(
                train_percentage,
                2
            ),

        "test_percentage":
            round(
                test_percentage,
                2
            ),

        "formats":
            dict(format_counter),

        "dimensions":
            dict(dimension_counter),

        "most_common_dimension":
            most_common_dimension,

        "most_common_format":
            most_common_format,

        "duplicate_count":
            len(duplicate_files),

        "duplicate_files":
            duplicate_files[:50],

        "imbalance_difference":
            imbalance_difference,

        "imbalance_percentage":
            round(
                imbalance_percentage,
                2
            )

    }

    return render(
        request,
        "client_b_view_dataset.html",
        context
    )



def client_b_dataset_image(
    request,
    split,
    class_name,
    filename
):



    if "client_b" not in request.session:
        raise Http404("Unauthorized")



    allowed_splits = {
        "train",
        "test"
    }

    allowed_classes = {
        "Abnormal",
        "Normal"
    }

    if split not in allowed_splits:
        raise Http404("Invalid dataset split")

    if class_name not in allowed_classes:
        raise Http404("Invalid class")



    dataset_dir = (
        Path(settings.BASE_DIR)
        / "dataset"
        / "client_B"
    ).resolve()



    image_path = (
        dataset_dir /
        split /
        class_name /
        filename
    ).resolve()



    try:

        image_path.relative_to(
            dataset_dir
        )

    except ValueError:

        raise Http404(
            "Invalid image path"
        )



    if not image_path.exists():
        raise Http404("Image not found")

    if not image_path.is_file():
        raise Http404("Invalid image")



    return FileResponse(
        open(
            image_path,
            "rb"
        )
    )

def client_b_train(request):



    if "client_b" not in request.session:
        return redirect("client_b_login")




    base_dir = Path(settings.BASE_DIR)

    model_dir = (
        base_dir /
        "model" /
        "client_B"
    )

    static_dir = (
        base_dir /
        "static" /
        "client_B"
    )

    train_script = (
        base_dir /
        "train_b.py"
    )




    required_model_files = [

        "best_client_B_efficientnetb0.keras",

        "client_B_efficientnetb0_final.keras",

        "client_B_metrics.csv",

        "client_B_metrics.json",

        "classification_report.csv",

        "training_history.csv",

        "model_summary.csv",

        "training_configuration.json"

    ]



    required_static_files = [

        "training_accuracy.png",

        "training_loss.png",

        "confusion_matrix.png",

        "roc_curve.png"

    ]




    model_exists = (

        model_dir.exists()

        and all(

            (
                model_dir / file
            ).exists()

            for file in required_model_files

        )

    )



    static_exists = (

        static_dir.exists()

        and all(

            (
                static_dir / file
            ).exists()

            for file in required_static_files

        )

    )



    training_exists = (

        model_exists

        and static_exists

    )



    if request.method == "POST":


        if not train_script.exists():

            return render(

                request,

                "client_b_train.html",

                {

                    "error":
                        "train_b.py not found.",

                    "training_exists":
                        training_exists

                }

            )


        try:


            result = subprocess.run(

                [

                    sys.executable,

                    str(train_script)

                ],

                cwd=str(base_dir),

                capture_output=True,

                text=True,

                timeout=7200

            )



            if result.returncode != 0:

                return render(

                    request,

                    "client_b_train.html",

                    {

                        "error":
                            "Client B training failed.",

                        "training_output":
                            result.stdout,

                        "training_error":
                            result.stderr,

                        "training_exists":
                            False

                    }

                )


            training_exists = True


        except subprocess.TimeoutExpired:

            return render(

                request,

                "client_b_train.html",

                {

                    "error":
                        "Training exceeded the 2-hour timeout.",

                    "training_exists":
                        False

                }

            )


        except Exception as e:

            return render(

                request,

                "client_b_train.html",

                {

                    "error":
                        f"Training error: {str(e)}",

                    "training_exists":
                        False

                }

            )



    if not training_exists:

        return render(

            request,

            "client_b_train.html",

            {

                "training_exists":
                    False,

                "model_exists":
                    model_exists,

                "static_exists":
                    static_exists

            }

        )



    metrics = {}

    metrics_file = (

        model_dir /
        "client_B_metrics.json"

    )


    try:

        with open(

            metrics_file,

            "r"

        ) as file:

            metrics = json.load(file)


    except Exception:

        metrics = {}



    training_history = []

    history_file = (

        model_dir /
        "training_history.csv"

    )


    try:

        history_df = pd.read_csv(

            history_file

        )

        training_history = (

            history_df

            .round(6)

            .to_dict(

                orient="records"

            )

        )


    except Exception:

        training_history = []



    classification_report = []

    classification_file = (

        model_dir /
        "classification_report.csv"

    )


    try:

        report_df = pd.read_csv(

            classification_file

        )

        classification_report = (

            report_df

            .fillna("")

            .round(4)

            .to_dict(

                orient="records"

            )

        )


    except Exception:

        classification_report = []



    model_summary = []

    model_summary_file = (

        model_dir /
        "model_summary.csv"

    )


    try:

        summary_df = pd.read_csv(

            model_summary_file

        )

        model_summary = (

            summary_df

            .fillna("")

            .to_dict(

                orient="records"

            )

        )


    except Exception:

        model_summary = []



    configuration = []

    configuration_file = (

        model_dir /
        "training_configuration.json"

    )


    try:

        with open(

            configuration_file,

            "r"

        ) as file:

            configuration = json.load(file)


    except Exception:

        configuration = {}



    training_accuracy_image = (

        "client_B/training_accuracy.png"

    )

    training_loss_image = (

        "client_B/training_loss.png"

    )

    confusion_matrix_image = (

        "client_B/confusion_matrix.png"

    )

    roc_curve_image = (

        "client_B/roc_curve.png"

    )


    context = {

        "training_exists":
            True,

        "metrics":
            metrics,

        "training_history":
            training_history,

        "classification_report":
            classification_report,

        "model_summary":
            model_summary,

        "configuration":
            configuration,

        "training_accuracy_image":
            training_accuracy_image,

        "training_loss_image":
            training_loss_image,

        "confusion_matrix_image":
            confusion_matrix_image,

        "roc_curve_image":
            roc_curve_image

    }


    return render(

        request,

        "client_b_train.html",

        context

    )

def client_b_predict(request):


    if "client_b" not in request.session:
        return redirect("client_b_login")



    base_dir = Path(settings.BASE_DIR)

    client_b_model_path = (
        base_dir /
        "model" /
        "client_A" /
        "best_client_A_efficientnetb0.keras"
    )



    if not client_b_model_path.exists():

        return render(
            request,
            "client_b_predict.html",
            {
                "error":
                    "Client B EfficientNetB0 model is not available. "
                    "Please train Client B model first."
            }
        )



    prediction = None
    probability = None
    abnormal_probability = None
    normal_probability = None



    if request.method == "POST":

        uploaded_file = request.FILES.get(
            "ecg_image"
        )



        if not uploaded_file:

            return render(
                request,
                "client_b_predict.html",
                {
                    "error":
                        "Please select an ECG image."
                }
            )



        allowed_extensions = [

            ".png",
            ".jpg",
            ".jpeg",
            ".bmp",
            ".tif",
            ".tiff"

        ]

        file_extension = Path(
            uploaded_file.name
        ).suffix.lower()


        if file_extension not in allowed_extensions:

            return render(
                request,
                "client_b_predict.html",
                {
                    "error":
                        "Invalid image format. "
                        "Please upload PNG, JPG, JPEG, BMP, TIF or TIFF."
                }
            )


        try:

            temp_dir = (
                base_dir /
                "static" /
                "client_B" /
                "prediction"
            )

            temp_dir.mkdir(
                parents=True,
                exist_ok=True
            )


            temp_path = (
                temp_dir /
                uploaded_file.name
            )


            with open(
                temp_path,
                "wb+"
            ) as destination:

                for chunk in uploaded_file.chunks():

                    destination.write(
                        chunk
                    )



            client_b_model = tf.keras.models.load_model(
                client_b_model_path
            )



            image = tf.keras.utils.load_img(

                temp_path,

                target_size=(
                    224,
                    224
                )

            )


            image_array = tf.keras.utils.img_to_array(
                image
            )



            image_array = np.expand_dims(
                image_array,
                axis=0
            )



            y_probability = client_b_model.predict(

                image_array,

                verbose=0

            )[0][0]


            normal_probability = float(
                y_probability
            )

            abnormal_probability = float(
                1 - y_probability
            )



            if y_probability >= 0.5:

                prediction = "Normal"

            else:

                prediction = "Abnormal"



            probability = (

                normal_probability

                if prediction == "Normal"

                else abnormal_probability

            )



            image_url = (

                settings.STATIC_URL +

                "client_B/prediction/" +

                uploaded_file.name

            )



            context = {

                "prediction":
                    prediction,

                "probability":
                    probability,

                "normal_probability":
                    normal_probability,

                "abnormal_probability":
                    abnormal_probability,

                "image_url":
                    image_url

            }


            return render(

                request,

                "client_b_predict.html",

                context

            )


        except Exception as e:

            return render(

                request,

                "client_b_predict.html",

                {

                    "error":
                        f"Prediction error: {str(e)}"

                }

            )



    return render(

        request,

        "client_b_predict.html"

    )

def client_b_feedback(request):

    if "client_b" not in request.session:
        return redirect("client_b_login")

    client_name = request.session["client_b"]

    if request.method == "POST":

        rating = request.POST.get("rating")

        short_note = request.POST.get("short_note")

        query = """
        INSERT INTO feedback
        (user_name, rating, short_note, status)
        VALUES (%s, %s, %s, %s)
        """

        values = (
            client_name,
            rating,
            short_note,
            "Pending"
        )

        cursor.execute(
            query,
            values
        )

        mydb.commit()

    # GET CLIENT B FEEDBACKS

    query = """
    SELECT * FROM feedback
    WHERE user_name=%s
    """

    cursor.execute(
        query,
        (client_name,)
    )

    feedbacks = cursor.fetchall()

    context = {
        "feedbacks": feedbacks
    }

    return render(
        request,
        "client_b_feedback.html",
        context
    )

def logout(request):

    request.session.flush()

    return redirect("index")



from django.urls import path
from . import views

urlpatterns = [
    # Index
    path('', views.index, name='index'),

    # Admin
    path('admin_login/', views.admin_login, name='admin_login'),
    path('admin_home/', views.admin_home, name='admin_home'),
    path('admin_view_feedbacks/', views.admin_view_feedbacks, name='admin_view_feedbacks'),
    path('verify_feedback/<int:feedback_id>/', views.verify_feedback, name='verify_feedback'),
    path('admin_view_dataset/', views.admin_view_dataset, name='admin_view_dataset'),
    path('admin_dataset_image/<str:client>/<str:split>/<str:class_name>/<str:filename>/', views.admin_dataset_image, name='admin_dataset_image'),
    path('admin_federated_train/', views.admin_federated_train, name='admin_federated_train'),
    path('client_a_predict/', views.client_a_predict, name='client_a_predict'),

    # Client A
    path('client_a_login/', views.client_a_login, name='client_a_login'),
    path('client_a_home/', views.client_a_home, name='client_a_home'),
    path('client_a_train/', views.client_a_train, name='client_a_train'),
    path('client_a_feedback/', views.client_a_feedback, name='client_a_feedback'),
    path('client_a_view_dataset/', views.client_a_view_dataset, name='client_a_view_dataset'),
    path('client_a/dataset/image/<str:split>/<str:class_name>/<str:filename>/', views.client_a_dataset_image, name='client_a_dataset_image'),

    # Client B
    path('client_b_login/', views.client_b_login, name='client_b_login'),
    path('client_b_home/', views.client_b_home, name='client_b_home'),
    path('client_b_view_dataset/', views.client_b_view_dataset, name='client_b_view_dataset'),
    path('client_b/dataset/image/<str:split>/<str:class_name>/<str:filename>/', views.client_b_dataset_image, name='client_b_dataset_image'),
    path('client_b_train/', views.client_b_train, name='client_b_train'),
    path('client_b_feedback/', views.client_b_feedback, name='client_b_feedback'),
    path('client_b_predict/', views.client_b_predict, name='client_b_predict'),

    # Logout
    path('logout/', views.logout, name='logout'),
]
_base_ = ['./segman_b_scale_refine_20261127.py']
custom_imports = dict(imports=['mmseg.datasets.matian_views_20261120',
                              'mmseg.models.segmentors.appearance_refine_20261127'],
                      allow_failed_imports=False)
model = dict(type='AppearanceRefine20261127')
work_dir = 'outputs/segman_b_appearance_refine_20261127'

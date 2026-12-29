_base_ = ['./segman_b_matian_detail_20261120.py']
from mmcv import Config
model=Config.fromfile('local_configs/segman/base/segman_b_lars_base_20261119.py').model.to_dict()
model.update(_delete_=True,type='JointMaritime20261124')
model.pop('consistency_weight',None)
model['decode_head']['type']='JointMaritimeHead20261124'
del Config
custom_imports=dict(imports=['mmseg.datasets.matian_views_20261120',
                             'mmseg.models.segmentors.joint_maritime_20261124'],allow_failed_imports=False)
work_dir='outputs/segman_b_joint_maritime_20261124'

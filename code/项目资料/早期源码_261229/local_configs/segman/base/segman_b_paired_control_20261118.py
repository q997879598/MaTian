_base_ = ['./segman_b_paired_fog_20261118.py']

# Identical paired RGB batches, labels, optimizer, augmentation and validation.
# Remove both the detail head and the cross-weather consistency objective.
model = dict(consistency_weight=0.0, decode_head=dict(type='SegMANDecoder'))

# model_com.py
# -*- coding: utf-8 -*-
"""Common (TopNet) encoder & decoder shared by the JSPNet model.

This module provides the TopNet base network used by model.py:

* TopNet_get_encoder    -- downsampling encoder
* TopNet_create_decoder -- upsampling decoder
"""

import tensorflow as tf
import tf_ops.tf_module as tf_module


def _pointnet_layer(inputs, out_channels, is_training, name, use_bn=True):
    """A 1x1 convolution (channels-last) with optional batch norm + ReLU."""
    net = tf.layers.conv1d(
        inputs=inputs,
        filters=out_channels,
        kernel_size=1,
        strides=1,
        padding='same',
        data_format='channels_last',
        activation=None,
        use_bias=(not use_bn),
        kernel_initializer=tf.glorot_normal_initializer(),
        name=name)
    if use_bn:
        net = tf.layers.batch_normalization(
            inputs=net,
            training=is_training,
            data_format='channels_last',
            name=name + '_bn')
    net = tf.nn.relu(net)
    return net


def _grouping_block(xyz, xyz_s, features, out_channels, radius, nsample,
                    is_training, name):
    """PointNet++ grouping block: query_ball_point + group_point + 1x1 conv + max."""
    idx, _ = tf_module.query_ball_point(radius, nsample, xyz, xyz_s)
    grouped = tf_module.group_point(features, idx)
    net = _pointnet_layer(grouped, out_channels, is_training, name)
    net = tf.reduce_max(net, axis=2)
    return net


def _upconv(source_feat, source_xyz, target_xyz, out_channels, is_training, name):
    """3NN (bilinear) upsampling of source_feat onto target_xyz + 1x1 conv."""
    dist, idx = tf_module.three_nn(target_xyz, source_xyz)
    weight = tf.ones_like(dist) / 3.0
    up = tf_module.three_interpolate(source_feat, idx, weight)
    return _pointnet_layer(up, out_channels, is_training, name)


def TopNet_get_encoder(xyz, is_training):
    """Downsampling TopNet encoder. Returns a dict of per-level xyz/features."""
    end_points = {}
    N = int(xyz.get_shape().as_list()[1])
    n1 = max(N // 4, 1)
    n2 = max(N // 16, 1)
    n3 = max(N // 64, 1)

    end_points['xyz0'] = xyz
    f0 = _pointnet_layer(xyz, 64, is_training, 'enc_l0')
    end_points['features0'] = f0

    idx1 = tf_module.farthest_point_sample(xyz, n1)
    xyz1 = tf_module.gather_point(xyz, idx1)
    end_points['xyz1'] = xyz1
    f1 = _grouping_block(xyz, xyz1, f0, 128, 0.2, 64, is_training, 'enc_l1')
    end_points['features1'] = f1

    idx2 = tf_module.farthest_point_sample(xyz1, n2)
    xyz2 = tf_module.gather_point(xyz1, idx2)
    end_points['xyz2'] = xyz2
    f2 = _grouping_block(xyz1, xyz2, f1, 256, 0.4, 32, is_training, 'enc_l2')
    end_points['features2'] = f2

    idx3 = tf_module.farthest_point_sample(xyz2, n3)
    xyz3 = tf_module.gather_point(xyz2, idx3)
    end_points['xyz3'] = xyz3
    f3 = _grouping_block(xyz2, xyz3, f2, 256, 0.8, 16, is_training, 'enc_l3')
    end_points['features3'] = f3

    return end_points


def TopNet_create_decoder(end_points, is_training, num_cls=13, ins_dim=64):
    """Upsampling TopNet decoder. Returns (semantic_logits, instance_feat)."""
    xyz0 = end_points['xyz0']
    xyz1 = end_points['xyz1']
    xyz2 = end_points['xyz2']
    xyz3 = end_points['xyz3']
    f0 = end_points['features0']
    f1 = end_points['features1']
    f2 = end_points['features2']
    f3 = end_points['features3']

    # bottleneck
    net = _pointnet_layer(f3, 256, is_training, 'dec_b0')

    # up 64 -> 256
    net = _upconv(net, xyz3, xyz2, 256, is_training, 'dec_u1')
    net = tf.concat([net, f2], axis=-1)
    net = _pointnet_layer(net, 128, is_training, 'dec_b1')

    # up 256 -> 1024
    net = _upconv(net, xyz2, xyz1, 128, is_training, 'dec_u2')
    net = tf.concat([net, f1], axis=-1)
    net = _pointnet_layer(net, 128, is_training, 'dec_b2')

    # up 1024 -> N
    net = _upconv(net, xyz1, xyz0, 64, is_training, 'dec_u3')
    net = tf.concat([net, f0], axis=-1)
    net = _pointnet_layer(net, 64, is_training, 'dec_b3')

    # semantic head
    sem = _pointnet_layer(net, 32, is_training, 'dec_sem0', use_bn=False)
    sem = tf.layers.conv1d(
        sem, num_cls, 1, activation=None,
        kernel_initializer=tf.glorot_normal_initializer(), name='sem_logits')

    # instance head (feature used for clustering)
    ins = _pointnet_layer(net, ins_dim, is_training, 'dec_ins0', use_bn=False)

    return sem, ins


def TopNet(xyz, is_training, num_cls=13, ins_dim=64):
    """Full TopNet (encoder + decoder). Returns (sem, ins, end_points)."""
    end_points = TopNet_get_encoder(xyz, is_training)
    sem, ins = TopNet_create_decoder(end_points, is_training, num_cls=num_cls,
                                     ins_dim=ins_dim)
    return sem, ins, end_points

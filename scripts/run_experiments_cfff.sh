# 假设都在cfff里，初始路径已经在FT-vesselFM-cfff/vesselfm里

# python -m vesselfm.seg.finetune_pcct --config-name=ft_intracranial_10
# cd ../
# python scripts/infer_and_metrics.py --data_type intracranial --shot 10
# cd ./vesselFM

# python -m vesselfm.seg.finetune_pcct --config-name=ft_intracranial_20
# cd ../
# python scripts/infer_and_metrics.py --data_type intracranial --shot 20
# cd ./vesselFM

# python -m vesselfm.seg.finetune_pcct --config-name=ft_intracranial_50
# cd ../
# python scripts/infer_and_metrics.py --data_type intracranial --shot 50
# cd ./vesselFM


# python -m vesselfm.seg.finetune_pcct --config-name=ft_fullvessel_1
# cd ../
# python scripts/infer_and_metrics.py --data_type fullvessel --shot 1
# cd ./vesselFM

# python -m vesselfm.seg.finetune_pcct --config-name=ft_fullvessel_3
# cd ../
# python scripts/infer_and_metrics.py --data_type fullvessel --shot 3
# cd ./vesselFM

# python -m vesselfm.seg.finetune_pcct --config-name=ft_fullvessel_5
# cd ../
# python scripts/infer_and_metrics.py --data_type fullvessel --shot 5
# cd ./vesselFM

# python -m vesselfm.seg.finetune_pcct --config-name=ft_fullvessel_10
# cd ../
# python scripts/infer_and_metrics.py --data_type fullvessel --shot 10
# cd ./vesselFM

# python -m vesselfm.seg.finetune_pcct --config-name=ft_fullvessel_20
# cd ../
# python scripts/infer_and_metrics.py --data_type fullvessel --shot 20
# cd ./vesselFM

# python -m vesselfm.seg.finetune_pcct --config-name=ft_fullvessel_50
# cd ../
# python scripts/infer_and_metrics.py --data_type fullvessel --shot 50
# cd ./vesselFM


python -m vesselfm.seg.finetune_pcct --config-name=ft_intracranial_full
cd ../
python scripts/infer_and_metrics.py --data_type intracranial --shot full
cd ./vesselFM


python -m vesselfm.seg.finetune_pcct --config-name=ft_fullvessel_full
cd ../
python scripts/infer_and_metrics.py --data_type fullvessel --shot full
cd ./vesselFM